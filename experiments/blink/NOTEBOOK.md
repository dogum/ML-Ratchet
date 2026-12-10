# Blink notebook

Dated entries. Add new ones at the bottom; don't rewrite old ones.

## 2026-12-09: the bucket and the sandbox

- Roman's public bucket (`s3://stpubdata/roman/public/`) is reachable over plain HTTPS from a cloud workspace,
  no account. 49 programs. Per program: `L2/` calibrated exposures (one `_cal.asdf` of about 207 MB per detector,
  18 detectors per exposure, plus `_wcs.asdf`, previews), `L3/` sky-cell coadds, `L4/` per-detector source
  catalogues (`_cat.parquet`, about 32 MB) and segmentation maps.
- Read the YAML header of one detector file per exposure with HTTP range requests (first 64 KB, 2.1 MB for program
  1008): 16,051 exposures. Calibrated frames total about 60 TB, 53 TB without darks. 1,672 imaging exposures lie
  within 15° of the ecliptic.
- Best moving-object target: program 1083 (listed as Orion/Trapezium) also spent Sept 30 – Oct 1 on one field
  right on the ecliptic (λ 300.9°, β 0.0°): 120 exposures of 294 s over 13.8 h. 24 F146 frames 5.2 min apart,
  then 48 F106 and 48 F158. Second: program 1054's early bulge fields (β ≈ −5.8°), six fields, 45 frames each on
  Sept 29–30.
- Context: Roman Cycle 1 archival program 19019 (PI Napier) plans a Kuiper Belt search of the bulge survey images.
  The 1083 field is not part of that survey.
- Built the Blink sandbox (synthetic frames, Roman and TESS presets, drag-a-path stack, full sweep, rate-to-distance
  and brightness-to-size readout), with the bucket map at the bottom.

## 2026-12-10: run 1, detector WFI07 of the 1083 ecliptic field

Set-up (before searching)
- 24 F146 frames downloaded (5.2 GB, about 50 MB/s). Data in DN/s, `err` and `var_poisson` as float16, lz4-compressed
  blocks. Zero point 26.98 AB for 1 DN/s from the photometry keywords.
- 5.9% of pixels carry a DQ flag; the masked set is listed in PREREG.md.
- WCS registration: exposures 2–24 agree to 0.03 px; exposure 1 sits 0.28 px off, so it was dropped (23 frames).
- Pixel-averaged PSF from 88 isolated stars: peak 23% of flux, central 3×3 holds 72%. A Gaussian of σ 0.70 px gets
  98.9% of the ideal matched-filter efficiency.
- Difference images: `err` overstates the noise a little (robust spread 0.90 before template inflation), and
  |z| > 5 happens 20× more than Gaussian (unflagged cosmic rays), hence the ±4σ clip.
- Expected drift for circular orbits at this geometry (114.5° east of the Sun): 40 AU → 0.90″/hr westward,
  20 AU → 1.33″/hr, 300 AU → 0.17″/hr. Bound bodies beyond 15 AU cannot drift eastward here.
- PREREG.md written 02:10 UTC.

Results
- Search: 191 paths × 16.7 M start pixels, 136 s. Significance scale 0.962. 12 peaks ≥ 6.5σ.
- Vetting: 9 pass. The 3 that fail are one fast, bright object crossing near (300, 2450) that the grid cannot hold.
- Mirrored control (prograde half): 15 peaks ≥ 6.5σ, every one sitting on object 1, object 2 or the fast object.
  None from noise alone. Two pass vetting, both on the fast object.
- Confirmation: all 9 reappear where predicted in both later filters. Combined significance 12 to 91σ. The same
  ±3 px, ±0.6 px/hr window at 150 random places per object reaches 2.1σ (median) and about 3.6σ (99th percentile).
- Completeness from 300 injected movers: 167 of 168 brighter than F146 27.4 recovered, 50% at 27.85, none past 28.3.
- The nine: F146 25.93 to 28.15; westward drift 0.65–0.97″/hr; circular-orbit distances 36.5–64 AU, five of
  them 41–46 AU. Object 7 moves 0.27″/hr across the ecliptic, object 3 0.14″/hr. Rough sizes 9–83 km
  (V ≈ F146 + 0.5, albedo 0.16–0.04).
- Fast object at (308, 2454): 2.24″/hr, eastward and steeply across the ecliptic. Most likely a small main-belt
  asteroid near its turnaround. Not classified.

Surprises and things that went wrong
- JUMP_DET flags the cores of bright movers (flux arrives mid-ramp), so they look like rings in single frames.
  Harmless for faint ones; worth revisiting for bright, fast ones.
- One F146 file arrived truncated because its folder was moved during the download; re-fetched and size-checked.
- First version of the drift calculation multiplied the orbital speed twice; caught because the distances made no
  sense, fixed before searching.
- Known-object check not done: JPL's small-body identification service is unreachable from the workspace.

Open
- Whether this becomes an ML-Ratchet branch is undecided (Greg).
- Next: known-object check with Roman's L2 position, the other 17 detectors, the bulge fields of 1054, and a
  vetting model trained on injections.

## 2026-12-10: into ML-Ratchet

- Moved the experiment into ML-Ratchet as `experiments/blink/` on branch `blink`, with a write-up in
  `docs/experiments/blink.md`. LOG.md became this NOTEBOOK.md. Both artifact pages are committed under `pages/`
  with their sources and a builder; rebuilt pages are byte-identical to the published ones.
- The exposure manifest is committed gzipped (5.3 MB → `exposures.csv.gz`). Downloads stay in `work/`, which the
  repo ignores.
- Help wanted: `ssd-api.jpl.nasa.gov` is unreachable from the cloud workspace (shell times out; the fetch tool
  returned an error), so the known-object check waits for a machine that can reach it.
