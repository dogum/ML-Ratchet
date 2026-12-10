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

## 2026-12-10: run 2, the other 17 detectors (in progress)

Set-up
- PREREG_run2.md written 03:05 UTC, before any new detector was searched. Same search, vetting and confirmation as
  run 1; frames fetched by HTTP range reads (data, dq and err blocks only, about half the bytes); F146 frames more
  than 0.15 px off the night's median registration dropped; mirrored search on every detector.
- Each detector runs as one resumable chain (`pipeline/run_detector.sh`), about 6 minutes, frames deleted after.

Added after WFI02, not in PREREG_run2
- WFI02's mirrored search gave 3 peaks that pass vetting and sit on no westward mover, at 13–18 px/hr eastward.
  So from WFI04 on, mirrored peaks that pass vetting get the same confirmation in the later frames, and every
  confirmed object (both searches) leaves small per-frame cutouts in `work/cutouts/` before the frames go.
  WFI01–03 get these steps at the end of the loop, which means fetching their frames again.
- WFI07's two vetted mirrored peaks (ghosts of run 1's fast object) went through the same confirmation: neither
  came back (2.6σ and 2.9σ; the null windows' 99th percentile is 3.4σ).
- WFI06's one vetted off-track mirrored peak (6.6σ) did not come back either (2.6σ against 2.8σ).

A correction to my own geometry
- At this pointing a circular orbit drifts east only inside about 6 AU. Between about 6.5 and 15 AU it drifts west
  at the same rates as objects 30–100 AU out: 0.81″/hr reads as about 8 AU or about 45 AU. Run 1 took the far
  reading without saying so. PREREG.md's statement (nothing beyond 15 AU drifts east) is still true, but the
  mirrored half is not empty of real bodies: anything near 5 AU drifts east at 1–1.8″/hr, inside the grid. Along
  this line of sight 4.8 AU from the Sun is heliocentric longitude 312°, 181° from Jupiter (131°): the Hilda
  group's lobe opposite Jupiter, where Hildas are near aphelion. An aphelic Hilda (a 3.97 AU, e 0.2) would drift
  about 1.5″/hr east. A hypothesis for WFI02's peaks until they are confirmed and measured.

Parallax distances (pipeline/astrometry.py)
- Roman accelerates around the Sun at about 6 mm/s². Here that makes a distant object's westward drift speed up
  during the night, in proportion to 1/distance: at the F106 stop (22:10 UT) an object 8 AU away is 1.6 px ahead
  of steady motion between the F146 and F158 stops, one 40 AU away 0.32 px. The across-track part is under 0.1 px.
- Method: per epoch, frames put on the reference grid with their stored maps, a per-band median template
  subtracted, shifted to the band's mean time, clipped and stacked; Gaussian fit; errors the larger of the fit's
  and an 8-group jackknife. Up to 16 stars near each object tie the three filters together (offsets so far 0.02–0.05
  px). Then a straight-line heliocentric motion plus the Sun's pull, seen from Roman's recorded positions
  (results/observer.json, from the WCS files' ephemeris), fitted with the distance profiled on a grid.
- Check on WFI07, before using it anywhere else: copies of each of the 9 objects planted at 6, 10, 20, 40 and
  80 AU into the object's own cutouts and measured blind. All 45 true distances fell inside the 1σ interval;
  median recovered/true 0.97–1.01 at each distance. The intervals err wide.
- WFI07's nine: distances 26–66 AU; the 5–15 AU reading ruled out at 3σ or more for 7 of 9 (Δχ² 10–91), at 2σ for
  the faintest (Δχ² 4.2). Three sit nearer than their circular-orbit reading (26, 28, 32 AU against 43, 40, 37),
  one farther (66 against 44); the faint ones have wide intervals.

Things that went wrong
- Running WFI02's catch-up fetch alongside WFI05's search went over the workspace's memory limit; the kernel killed
  the fetch. The catch-ups now run at the end of the loop, one thing at a time.
