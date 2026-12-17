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

## 2026-12-10, later: parallax, revised; where the field points

Parallax fixes, after the planted copies on WFI09 and WFI10 came back biased
- The reference-star fits rejected almost every star: bright stars never match a Gaussian, so reduced χ² ran
  60–490 against a cut of 50. Most cutouts fell back to no correction at all. The cut is gone; stars must now be
  centred, nearly unmasked and 0.6–1.1 px wide. Cutouts now keep 5–12 stars, and the F106-to-F146 offsets they
  measure are real: about +0.03 px in x and −0.02 px in y on WFI10, consistent from object to object.
- Planted copies were put in through the same frame maps that carry that offset, so they never had it, and then had
  the correction subtracted anyway. Plants now carry the measured offset, like a real source would.
- A distance is now allowed only where the speed across the line of sight stays under the escape speed at that
  distance. That caps the far end for faint objects (it was running to the 400 AU grid edge).
- Objects get a quality flag: edge (more than 15% of the fit window off the cutout), faint (any stop under 3σ) or
  inconsistent (χ² over 9 with one degree of freedom). Flagged objects get no parallax distance.
- After the fixes, on WFI04–14: planted copies come back with median recovered/true 1.005, 0.999 and 1.016 at 8,
  20 and 45 AU, and 139 of 174 true distances fall inside the 1σ interval (80%). The intervals are a little wide.
  The earlier "45 of 45" on WFI07 came from intervals inflated by the missing star correction.

Where the field points
- Along this line of sight, 30 AU from the Sun is heliocentric longitude 302.85°. Neptune is at 2.65°, so its
  trailing Lagrange point L5 is at 302.65°: the field looks 0.2° from L5, the centre of Neptune's L5 Trojan cloud.
  4.5 AU out the line of sight is at 312.9°, 178° from Jupiter (131.1°): the Hilda lobe opposite Jupiter.
  Numbers in results/geometry.json (pipeline/geometry.py, astropy built-in ephemeris).
- The public bucket (manifest of Dec 8) has no other Roman visit to this spot, so no orbits from Roman data yet.
  Program 1083's title in the headers is "CAR-916.5: Orion Nebula/Trapezium Cluster", which does not match this
  pointing; I don't know why the program spent a night here.
- Context for the count: JWST's deepest TNO search (Eduardo et al. 2026, arXiv:2609.09044) found 27 TNOs in
  0.05 deg², 1.1° off the ecliptic, to F150W2 28.8 at 40% detection.

## 2026-12-10, 05:00 UTC: run 2 finished

Search, all 18 detectors under PREREG_run2
- 150 peaks ≥ 6.5σ, 134 pass vetting, 118 confirmed in the later frames, 7 left the detector before them, 9 did not
  reappear. Significance scale 0.947–0.980; no detector flagged. WFI10 had the most peaks (24) and the most
  vetting failures (10); its confirmed count (10) is in line with the others.
- 118 objects in 18 × 0.0153 deg²: about 430 per deg² to F146 ≈ 27.9.

Mirrored control
- 70 peaks: 55 on real westward movers, 15 off them, 5 of those pass vetting. All 5 went through confirmation.
  3 did not come back (WFI06, WFI12, and WFI02's edge-of-grid peak). Two on WFI02 did: (2048, 3855) at 47σ → 46σ,
  and (977, 561) at 39σ → 7.5σ, seen in F106 but under 2σ in F158. Both drift east, 1.50 and 1.89″/hr.
- Parallax for (2048, 3855): 6.4 AU from the Sun (5.8–7.2), crossing the line of sight at 13.5 km/s against 11.8 for
  a circular orbit there. Planted copies at 4.5 and 8 AU come back at 4.44 and 8.2. So my Hilda guess is out for
  this one: Hildas do not reach 5.8 AU. An eccentric orbit, inside its semi-major axis: a Centaur- or comet-like
  body about 1 km across. (977, 561) is flagged faint at the F158 stop, so no distance; a body a few AU out bends
  away from a straight-line prediction by several pixels over the night, which would explain the weak F158.

Parallax across the field
- 107 measured, 11 flagged (1 edge, 9 faint at one stop, 1 inconsistent). The 5–15 AU reading is ruled out at 3σ
  or more for 78, at 2–3σ for 18, undecided for 11. Median 41.7 AU; middle half 33.8–53.2 AU.
- Planted copies: 318 measured (3 more failed to plant), 259 inside the 1σ interval (81%); median recovered/true
  1.005, 0.999, 0.996 at 8, 20, 45 AU. Cross-track residuals, which should be zero, have pull RMS 0.84: the
  errors are, if anything, a bit large.
- 25 objects' intervals leave out their circular-orbit distance by more than 3 AU (14 nearer, 11 farther). The
  brightest object (WFI14, F146 25.44) reads 43 AU by the circular rule and 27 AU (25–30) by parallax: inside
  Neptune's orbit, crossing at 7.1 km/s where a circular orbit gives 5.7. Its cross-track residual is 2.2σ.
- 12 objects have a best distance of 26–35 AU with the interval ending below 42 AU.

Neptune's L5, done properly
- Placing L5 in Neptune's own orbital plane (inclined 1.77°) puts it at ecliptic latitude +0.28°: 0.20° from the
  field centre as Roman saw it, on detector WFI12. Marked on the field page's map.

Pages and files
- Field page published (claude.ai/artifact/UWMnZsDBUFRfvk2jNYSC3d), source in pages/field/.
- results/field_catalog.csv has all 118 with both distances; results/prograde_catalog.json the two eastward movers.

## 2026-12-10, 22:35 UTC: P2 on a curved track, the guide, and the brightness scale

P2's distance, by curved-track stacking
- P2's F158 stop was under 2σ on the straight-line track. A body 4 AU out bends several pixels from a straight line
  over the night (Roman's acceleration, ∝ 1/distance), so its last stop falls outside a straight-line window.
- Its true drift, (16.7, −11.2) px/hr = 2.19″/hr, was off the vetted grid path (14.6, −10.0); the saved cutout box
  missed the F158 track. Re-downloaded WFI02's frames and cut a wider box (pad 40 px).
- `pipeline/curve_scan.py`: for each trial distance (2–60 AU, 90 steps) fit the parallax model to the F146 and F106
  stops, predict the F158 positions, stack the F158 difference frames along them; 60 sideways tracks give the null.
  Then fit all three stops. `pipeline/astrometry.py` made importable for this (`main()`); a rerun on WFI02's mirror
  cutouts reproduced 5.91 and 7.88 AU and the same flags.
- P2: scan peak 3.98 AU at 41.8σ (null 99th percentile 1.79), F158 stop 49.6σ. 3.62 (3.40–3.85) AU from Roman, 4.14
  (3.92–4.36) from the Sun, 13.2 km/s across the line of sight against 14.7 for a circular orbit. The line of sight at
  that distance is 178° from Jupiter, where Hildas sit near aphelion: probably a Hilda.
- P1, same method: scan peak 5.61 AU at 37σ; 5.82 (5.40–6.28) AU from the Sun, 13.4 km/s against 12.3 circular.
  The straight-line pass had 6.4 (5.8–7.2).
- Both bodies' east/across drift now comes from the measured stops: P2 2.15″/hr east (the grid path said 1.89).

The guide
- `pages/guide/`: "How Blink works", the method from first principles with live pieces, the timeline, how sure each
  claim is, and which machine can run what. `pages/guide/build.py` fills in the numbers from the results.
  Published: https://claude.ai/artifact/JfYHyTQACm2u4RDY2JuZqJ

The brightness scale was off (what failed)
- A first count-slope fit (completeness-corrected maximum likelihood) gave α = 0.76 (0.69–0.83), far steeper than
  JWST's 0.29. It used the search's magnitudes with the plants' completeness curve. Both turned out wrong.
- Plants read faint: found plants brighter than 27.6 come back 0.64 mag fainter than planted (186 plants;
  `pipeline/plant_photometry.py`). A noise-free test of the injection and the search's flux readout
  (`pipeline/plant_readout_sim.py`) gives 0.77 of the flux (0.29 mag): plants are the average star shape placed by linear interpolation, broader than a real object,
  read at a whole pixel after whole-pixel shifts. The rest is the template.
- The search's median template keeps part of each mover's own light: a slow mover sits within a PSF width of a given
  pixel for about 5 of 24 frames, which drags that pixel's median up. And the search clips each pixel at ±4σ per
  frame, which caps bright objects: ν stalls near 50 however bright.
- `pipeline/photometry_check.py`: aperture photometry (r = 3 px; correction to the 13 × 13 box 0.910, median of
  844 stars) on F146 stacks whose median template leaves out, pixel by pixel, the frames with the object within 5 px.
  First version left the template empty in the middle of slow movers' tracks (all frames excluded), which left
  the sky in and drew streaks: 4 objects read up to 0.8 mag too bright. Fixed by keeping at least the 6 frames
  with the object farthest away.
- Check: a Gaussian fake mover (σ 0.70 px, 1 DN/s) planted 12 px beside each of the 118 objects comes back at
  0.997 ± 0.012 this way, 0.82 with the plain median template. Fake scatter is 1.73 × the pixel-weight error;
  magnitude errors are scaled by that.
- Real objects: the search's magnitudes read 0.29 mag faint (median of 43 at search magnitude 26.8–27.8); 18% of
  the light goes to the template (median). At the bright end the offset grows to 1.9 mag (object 2: 25.50 → 23.61).
- Completeness on the real objects' scale: detection depends only on the measured signal, so a real object is found
  as often as a plant 0.35 mag fainter in planted magnitude. 50% at F146 28.21 for real objects (27.85 planted).
- Count slope on total magnitudes 23.5–28.3 (117 objects), completeness shifted: α = 0.34 (0.30–0.38); 0.36 over
  23.5–27.6, 0.35 over 25.5–28.3, 0.30 over 26.0–28.3. Close to JWST's 0.29 (`pipeline/count_slope.py`).
- `field_summary.py` now writes `mag` (total), `mag_err` and `mag_search`; objects keep the numbers the search's
  brightness order gave them. The field page and the guide show total magnitudes.
- Sizes for V = F146 + 0.5: P1 about 2 km (albedo 0.04), P2 about 0.7 km (albedo 0.05).
- Not changed: the search itself, its candidates, vetting and confirmation. The search loses about 0.25 mag of depth
  to its template; a per-frame template from frames 40+ minutes away would keep it (a run 3, pre-registered first).

## 2026-12-10, 22:55 UTC: one zero point for 18 detectors (what failed), and a first look at colours

Zero points
- Runs 1 and 2 turned DN/s into magnitudes with 26.977 on every detector. Reading each frame's own photometry
  keywords (`pipeline/zeropoints.py`, one header per detector and filter by range request) gives F146 zero points of
  26.95 (WFI01) to 27.36 (WFI18), and WFI07's is 27.023. F106 and F158: 25.71–26.12 and 25.75–26.17.
- Check: the sky in DN/s varies 8.3% across the 18 detectors; times each detector's conversion it is uniform to 1.0%
  (0.315–0.324 MJy/sr). So the keywords hold and one zero point did not.
- Total magnitudes now use each detector's zero point. The search's own magnitudes are left as they were
  (`mag_search`); the light the search misses is now measured as a flux ratio, which does not depend on zero points.
  The brightest object is F146 23.81 (object 2, WFI08); the range is 23.81–28.56.
- Depth by detector: the zero point and the per-pixel noise in DN/s together move the depth by −0.03 to +0.06 mag
  from WFI07's. 50% completeness for real objects: 28.25 on WFI07, 28.22–28.31 across detectors, median 28.28.
- Count slope with each detector's own completeness: α = 0.36 (0.32–0.40) over 23.5–28.4 (115 objects); 0.35 over
  23.5–27.6, 0.37 over 25.5–28.4, 0.32 over 26.0–28.4. JWST: 0.29.
- Superseded from the 22:35 entry: brightest 23.61, depth 28.21, slope 0.34. The offsets (0.29 real, 0.64 plants)
  stand.

Colours, first look (`pipeline/colors.py`)
- F106 and F158 measured like F146: masked template, 3 px aperture, that filter's stars for the aperture correction,
  that filter's zero point; each filter stacked at the object's speed then (a quadratic through the three stops, which
  matters for the near bodies). No fake-mover check in these two filters yet; errors scaled by the F146 factor, 1.73.
- 24 objects have errors under 0.1 mag in all three. F106 − F158 median −0.11 (spread 0.11; about 0.08 beyond the
  errors); the Sun is about −0.12. F106 − F146 median −0.13 and F146 − F158 +0.01 anticorrelate (−0.66): the F146
  stack, taken 5 and 11 hours before the others, moves both together. A spinning, elongated body does that; so would
  an F146 measurement error. Each conversion keyword carries about 6%, so a colour's zero is uncertain by ~0.08 mag.
- P2: F106 − F146 −0.35, F146 − F158 +0.25: F146 is the odd one out again. A 0.7 km body spinning in hours can do it.

## 2026-12-10, 23:05 UTC: curved tracks for two flagged objects (WFI02)

- Only WFI02's and WFI07's frames are still on disk, so `pipeline/curve_scan.py` could be tried on two of the 10
  objects flagged "faint at one stop": 109 and 100, both on WFI02 (`results/run2/wfi02/curve_scan_main.json`).
- 109 (F146 28.25 search, 1.44″/hr west and 0.64″/hr across): westward faster than any circular orbit in the
  ecliptic can drift here (1.38″/hr at most). Scan peak 20.6 AU at 3.5σ against sideways tracks at 2.5 (99th
  percentile) and 2.9 (max); F158 stop 3.2σ. Three-stop fit: 17.2 (13.0–25.2) AU from the Sun, 7.35 km/s across the
  line of sight against 7.18 for a circular orbit. Its across-track drift at that distance is 2.2 km/s out of the
  ecliptic plane, so the orbit is tilted by at least about 17°. A Centaur candidate on an inclined orbit, if the
  weak last stop holds. Kept flagged in the catalogue.
- 100 (0.62″/hr west): scan peak 5.9σ, but the sideways null reaches 5.1 here; the three-stop fit runs into the
  bound-orbit limit. No distance.

## 2026-12-12, 22:20 UTC: run 3's rules, a roadmap, and where the pages live

- `PREREG_run3.md` written before any run-3 code exists: a template per frame from frames at least 40 minutes away
  (8–15 frames each), fakes built from each detector's own 4×-sampled PSF and planted on all 18 detectors, each
  detector's zero point, the eastward grid to 60 px/hr with trailed filters, curved-track confirmation for eastward
  candidates, shuffled-time false alarms, and a gate: new code must reproduce run 2 on WFI07 first.
- Expected depth gain revised from "about 0.25 mag" to 0.1–0.2 mag. The template's light loss (18% median) comes back
  for bodies faster than about 4 px/hr, but a median of 8–15 frames is noisier than one of 23: noise per pixel rises
  by about 3%. The planted runs will measure it.
- `ROADMAP.md` and `pages/roadmap/` (built from `pages/roadmap/roadmap.json` by `pages/roadmap/build.py`), published at
  https://claude.ai/artifact/DzjkdeVvQ248Aj8DaUxAZi.
- Every published page has its source on the branch and matches the live version: the guide and the roadmap byte for
  byte (sha256), the field page by version, the sandbox and run 1 report line for line. The working data does not:
  `work/` (26 GB: frames, cutouts, planted runs) is outside git by the repo's rules and lives only in the cloud
  workspace.

## 2026-12-12, 22:40 UTC: keeping the working data

- The planted runs' useful part is small: each run's injected list, candidate list and grid (62 KB per run). Copied
  to `results/run1/plants/inject1` and `inject2`; `plant_photometry.py` reproduces `results/run1/plant_photometry.json`
  exactly from them. The 160 MB per run of per-pixel search maps stays outside git; a rerun makes them again.
- The cutouts (121 files, 690 MB, already compressed) can't go in git. The Google Drive connector in this session can
  copy, rename, share and trash files but not create them, and Claude in Chrome was not reachable. Packed for a
  later upload into 187 parts of 3,700,000 bytes with SHA-256 sums and a readme (outside the repo, in the cloud
  workspace); the parts rebuild the archive byte for byte.
- The per-object image sets (`results/run1/assets.json`, `results/run2/*/assets.json`, `mirror_assets.json`; 5.4 MB)
  were kept out of git. `field_summary.py` builds the field page's gallery from them, and they were made from full
  frames that are gone, so they are now on the branch. The cutouts went to Greg as two zips (500 MiB per-file limit
  for downloads from the chat). What stays only in the workspace: the search's per-pixel maps (a rerun makes them),
  the downloaded frames (public), and the raw bucket headers (the manifest is on the branch).

## 2026-12-13, 02:01 UTC · Run 2 cutout recovery

Both archives passed CRC and array checks. The 53 + 68 cutouts cover all 118 westward and two eastward
objects on the 18 detectors. P2 has two box sizes. Each file contains 24 F146, 48 F106 and 48 F158 frames.
The SHA-256 inventory is in `results/cutouts.json`. On an M1, running `photometry_check.py` from these files
reproduced all 120 saved total magnitudes exactly and the same summary (844 reference stars, median masked
injection recovery 0.997). The arrays stay in ignored storage.

## 2026-12-13, 02:04 UTC · WFI07 CPU reference

On an Apple M1 (Python 3.12.13, NumPy 2.5.5, SciPy 1.18.1), range reads reproduced the archived
bad-pixel bits, frame times, median skies, errors and masked fractions. Exposure 1 failed the unchanged
registration cut. The 23-frame search tested 191 paths in 88.09 s. All 12 candidate records match the
archive exactly and the same nine passed vetting. The original pixel map was never committed. The new
one has 16,508,218 valid pixels and is the CPU comparison for Run 3. Hashes in `results/wfi07_cpu.json`.

## 2026-12-13, 02:06 UTC · Known-object screen

JPL SB Identification v1.1 replied at 02:02:47 UTC. The full-field second pass returned 103 rows, 45 on
detectors. All 120 detections had zero matches at the original 8″ radius. The second pass supplied no
position errors. A separate Astropy spherical match agreed on all 120 nearest names and the minimum,
14.681″ (#54 and 189674). Their motion differs in sign. Fixed three problems in the matcher before reporting:
P1/P2 were skipped, #28 and #34 have no F158 position, and this reply labels rates in arcsec/h, not deg/s.

The only slow westward JPL prediction was 2020 KO54 on WFI08, 75.9″ from #52. SBDB solution 1 uses a
28-day arc in 2020. As a check on its uncertainty only, Horizons (DES=2020 KO54, Earth centre, JD
2461314.225625 UT, quantities 36,37) gives formal 3σ semiaxes of 76,194″ and 1,448″. Those geocentric
errors are not a Roman match radius. No discovery or association follows from this check.

## 2026-12-13, 02:10 UTC · Gate and implementation choices before Run 3

The Metal shift-and-stack (MLX 0.32.5 on Apple M1) with Run 2 settings took 51.64 s for WFI07.
All 12 candidates, all finite pixels and the mask matched. RMS 0.0σ, identical map SHA-256.
The CPU still does template subtraction, separable filtering, three noise probes and final peak readout.
See `results/wfi07_metal.json`. The gate is rechecked locally before a new detector search.

Keep the Run 2 Cartesian 0.8 px/h spacing on both grids. For equal exposures, apply each path's kernel
after summing integer-shifted weighted differences and its square to shifted weights, with zero padding.
Trails use the measured 4× star PSF on a 13×13 stamp. The minimum weight is half a full stack at median
positive pixel weight times the squared kernel norm. Build the templates at the true times, then shuffle
the search timestamps with NumPy default_rng(1083), the same permutation on both grids of a detector.
One injected sky per detector uses seed 1083 + detector number. Recovery uses the Run 1 candidate rule
(within 3 px and 1.6 px/h on each axis). Apply it to the old tracks after confirmation as well.
Report 50% crossings by monotone bin fractions, leave unbracketed limits open. No new field slope or
field recovery verdict before all detectors finish.

## 2026-12-13, 02:29 UTC · First complete Run 3 detector, WFI07

The 23 retained frames used 8–15 references each. The 4× PSF used 88 stars. The 191 westward
and 2,457 eastward paths ran three times each (actual, shuffled and injected). The westward sample
recovered all nine old tracks. Two eastward signals passed confirmation. The curved scan uses 90
log-spaced distances and a ±0.6 px/h refinement on each velocity axis, with 60 displaced tracks at
the best fit. Both winners hit 2 AU and a velocity limit. Corrected the local WCS derivative's small
radial component and repeated the curved test, with no changes to the maxima or classifications.
The shuffled search produced six vetted peaks and zero confirmations. These are single-detector
checks. See `results/run3/wfi07.json` for every scan, injection, stack and control count.

Measured 15.4 GiB of disposable arrays. Verified the 33 aligned image stamps, the 200 injection
records and the report before releasing the WFI07 scratch arrays. Retained the CPU and Metal
comparison maps, metadata, small cutouts and the original external archives.

## 2026-12-13, 02:41 UTC · Portable report audit

Recomputed the nearest nominal JPL predictions on the sphere with Astropy. The local tangent-plane
approximation differed by at most 0.013″ on WFI07, including rounding. All names and classifications
are unchanged. Reassembled the same report from the retained small checkpoints after scratch cleanup.
The portable check verifies the gate, control permutation, counts, confirmation rules, injection totals,
images, photometry coverage and the Run 2 recovery inventory. The field test excludes detector exits
from its denominator and withholds its verdict until all 118 tracks are accounted for.

## 2026-12-13, 02:45 UTC · CUDA gate

A first Colab setup attempt stopped before searching. The launcher needed the same
`psf_width.py` step as the Mac reference. Added it and repeated the setup. Colab used an
NVIDIA L4, CuPy 14.2.0 and CUDA runtime 13.2. The trailed-kernel test against the direct CPU
filter passed before the reference search. The Run 2 CPU search took 157.80 s. CUDA took
57.41 s and reproduced the CPU map bit for bit, including the invalid mask. All 12 candidate
records equal the archived list. The CUDA gate passed before opening the WFI02 frames.

Compared the saved Mac and Colab CPU maps independently. Both have 16,508,218 valid pixels.
Just one finite value differs, at (4025, 1188) by 1.19 × 10⁻⁷σ. RMS 2.93 × 10⁻¹¹σ. The distinct
map hashes are correct. See `results/wfi07_hosts.json`, `wfi07_colab_cpu.json` and `wfi07_cuda.json`.

## 2026-12-13, 03:08 UTC · WFI02 pilot and diagnostics

WFI02 was selected because both of the original eastward detections are on it. This was the only
new Run 3 detector searched on Colab. The successful session took about 28 minutes including
provisioning and WFI07 parity. Public WFI02 frame preparation took about 12 minutes. Approximate
times below sum the reported template and search-block timers. Different detectors, candidate
counts, transfer rates and concurrent Mac work preclude a hardware-only comparison.

| Detector | Template passes | Three west searches | Three east searches | Sum |
|---|---:|---:|---:|---:|
| WFI07 · M1 | 126.1 s | 98.9 s | 868.8 s | 1093.8 s |
| WFI02 · L4 | 201.3 s | 31.9 s | 167.5 s | 400.7 s |

WFI02 west went 3 → 2 → 2, east 35 → 11 → 5, shuffled west 2 → 1 → 0 and shuffled east
8 → 1 → 0. P1 and P2 returned, with three additional eastward signals. The seven WFI02 starting
positions are at least 219 px apart. All five eastward signals exceed 17σ in each later filter.
Transferred the portable report and two parity records. Checked the CPU/GPU hashes, stamps, tests
and all injection counts, and applied the same spherical JPL calculation as on WFI07. Confirmed
that the Colab runtime was released.

After the pilot, refetched only WFI02's F146 frames temporarily on the Mac. The small follow-up boxes
reproduced the two recovered peak scores and showed #109 below threshold at 5.717σ. Twelve invalid
aperture pixels explain the missing brightness at (2336, 2597). Released those local arrays too.
No thresholds or classifications were changed. The two detectors were selected for specific checks,
so the 11/12 recovery should not be extrapolated to the field. No additional detector was started.

## 2026-12-13, 03:48 UTC · Field run

Kept the two pilot reports and started the other 16 detectors on a single Colab L4 using
`a4e3ce0`. The fresh WFI07 reference took 161.06 s on the host CPU and 57.65 s on the L4.
The significance maps were identical, with zero RMS difference across 16,508,218 valid pixels.
All 12 candidate records matched the archive, nine passed vetting. The CPU and CUDA map hashes
match the earlier Colab pilot.

Process four detectors per batch. Overlap downloads for the next detector with the search,
limit the queue to one detector ahead, and run independent later-frame checks concurrently.
This changes scheduling only. Each completed report must pass both remote and local validation
before inclusion in the review. The new field view maps the reported tracks, highlights earlier
westward misses and exports both the per-detector comparison and the combined track list.

## 2026-12-13, 04:28 UTC · First batch and a positional coincidence

WFI01, 03, 04 and 05 took 611, 517, 481 and 552 seconds respectively on the L4 after setup.
The intervals include waiting for any missing input frames, with prefetch within the batch.
At six detectors the comparison covers 41 earlier eligible tracks. Forty returned. No shuffled
track passed. WFI05 has a westward signal at (770, 2544) without a Run 2 association.

The WFI04 track at (3470, 914) falls 4.1606″ from the JPL prediction for 810876 (2021 HX17).
A post-run comparison using the WCS from F146 exposure 13 gives +0.9133″/h in declination.
The catalogue predicts −2.48″/h. The opposite signs argue against identifying them by proximity.
The comparison applies to all pairs within the original 8″ radius. No classification was changed.
See `pipeline/run3_motion.py` and `results/run3/motion.json`.

## 2026-12-13, 04:49 UTC · A surviving control

The westward shuffled peak at WFI08 (699, 3266) passed the later test at 27.61σ. To see whether
a real source could have contributed, evaluated both winning joint straight-line trials at the
actual follow-up times. Relative to #2 the reference-pixel offset is (6, −3) + t (−1.2, 0.6)
with t in hours. They cross five hours from the F146 midpoint. The paths are within one pixel
in 17 of 48 F106 frames and none of the 48 F158 frames. This makes real-source contamination
plausible. The shuffled count is retained exactly as observed. This is a post-run diagnostic,
implemented by west_controls in pages/review/build.py, using the archived timing metadata.

## 2026-12-13, 05:34 UTC · Interrupted stream

The first L4 client lost its connection after validating WFI11. Shutdown succeeded. Seven reports
remain. The wall clock advanced further than the client monotonic clock, and metered usage exceeded
the time estimate. On restart use the larger of both clocks for elapsed time and carry the larger of
the balance change and the local estimate into the next session. Save the digest beside each remote
report so the client can check for completed results before shutting down after a stream failure.
No changes to the search, thresholds or earlier reports.

## 2026-12-13, 06:45 UTC · All 18 detectors saved and checked

The second L4 allocation repeated the comparison on WFI07. Its CPU map took 163.57 s and the
CUDA map took 57.11 s, again with zero RMS and all 12 candidates identical. WFI12 through WFI18
completed on this allocation. The client retrieved and verified each report and released the VM.
No assignment was active after shutdown. The field used two CPU/GPU comparisons on Colab in
addition to the earlier WFI02 pilot. No full detector frames for the remaining field were stored
on the Mac. The 16 additional JSON reports together measure about 4.02 MiB.

The 16 completed detector intervals totaled 8,741.0 s with a median of 543.5 s. These intervals
include any remaining input waits, the searches, later-frame checks and report creation. They
exclude setup, WFI07 comparisons and work lost on disconnection. Group boundaries restart prefetch.
The server’s logs provided these durations. All 16 SHA-256 values matched the files on disk.

| Detector | Seconds | Detector | Seconds |
|---|---:|---|---:|
| WFI01 | 611.2 | WFI11 | 601.1 |
| WFI03 | 517.3 | WFI12 | 598.6 |
| WFI04 | 481.4 | WFI13 | 572.0 |
| WFI05 | 552.1 | WFI14 | 534.9 |
| WFI06 | 570.6 | WFI15 | 518.3 |
| WFI08 | 509.4 | WFI16 | 600.0 |
| WFI09 | 491.8 | WFI17 | 531.1 |
| WFI10 | 558.2 | WFI18 | 493.0 |

All 18 reports validated again from disk without fetching frames. Replayed the grid, vetting and
confirmation decisions from the saved scores and checked associations against the earlier catalogue.
Recovered 115 of 118 eligible westward objects. #57 failed the template check. No nearby grid
peak was retained for #99 or #109. Only #109 has a follow-up subthreshold measurement. All three
stay in the denominator. Both P1 and P2 returned. Two further westward and 22 further eastward
signals passed. The 141 accepted positions have no pair closer than 30 pixels on a single detector.

Three shuffled westward tracks passed. Besides WFI08, a control on WFI09 approached #8 within
one pixel in 45 frames and one on WFI14 approached #1 in 12 frames. None was removed. The
injection curves and measured magnitudes gave a slope of 0.404 for the 114 in-range westward
signals. See [RESULTS.md](RESULTS.md) for counts, calibration limits and distance caveats.
The field view now opens first and links the three misses and control paths to the data.

## 2026-12-13, 12:47 UTC · Pages published

Published the Run 3 field review at https://claude.ai/artifact/2SMnmcgFzWZpWb3sFR7BbL. Republished
the roadmap, guide and field pages from branch 50c5ec9. Rebuilding the guide and roadmap from source
reproduced the branch copies byte for byte before any link changed.

Relative links to repository files have nothing to open on claude.ai. They now open the file on
GitHub's `blink` branch. Links between pages use the live copies. The review's thumbnails live in
`pages/field/img/`. Its live copy carries those 120 PNGs (2.9 MB) as its own files, under `field/`.
The claude.ai viewer blocks downloads, so inside it the two CSV buttons copy to the clipboard. If the
clipboard is refused, the CSV appears selected in a text box. Checked in headless Chromium, opened
directly and inside a sandboxed frame: no console errors, no missing files, 18 detector rows copied,
thumbnails loaded both ways.

## 2026-12-14 · Distances for the nine flagged objects

Nine Run 2 objects had no parallax distance: seven faint at one stop, one at an edge (#118) and one
inconsistent (#45). Re-fetched the frames of WFI01, 03, 06, 10, 12, 13 and 16 by range requests on a
4-core cloud container, CPU only. Each detector took about 4 minutes. Cut 40 px boxes, up from 24, around
the named objects using the saved Run 2 decisions. Nothing was searched or re-decided
(`pipeline/flagged_distances.sh`). Ran `curve_scan.py` and `astrometry.py` on each box.

I fixed the acceptance rules before reading the outcomes. They are Run 2's own rules: every stop at 3σ or
more, χ² of 9 or less, and an interval not pinned at the 2 AU grid start or the 84–96 AU end. The WFI02
precedent adds one more: the scan peak must beat the maximum of 60 sideways null tracks.

- **#75, WFI10: 27.4 AU (21.9–37.3), heliocentric 27.9 AU.** Scan peak 10.5σ at 23 AU against a null
  maximum of 2.3. F158 stop 7.6σ, χ² 0.31. The F158 stop lies 35 px from the detector's x = 0 edge. Planted
  copies in the same box returned 8.4, 19.8 and 44.8 AU for 8, 20 and 45. This object joins the band near
  Neptune's distance. One night still cannot tell a Trojan from other bodies.
- **#85, WFI12:** scan peak 3.6σ against a null maximum of 1.2, but the F158 stop is 2.6σ and the
  interval runs 18.6–86 AU. There is a hint near 30–40 AU, but no distance.
- **#45, WFI01 (inconsistent):** the scan peak is 0.2σ, under the null maximum of 2.8. The F158 fit in the best
  stack reads 6.2σ at 9.5 AU, but the scan never picked that track. The object sits 100 px from the y edge, and
  the 45 AU planted copy came back inconsistent at 21 AU. The box is not trustworthy here. No distance.
- **#88, WFI06:** stops pass and the scan beats its null, but the three-stop χ² is 22. No distance.
- **#90 (WFI01), #107 (WFI03), #112 (WFI16), #113 (WFI13):** F158 stops at 1.0–2.9σ. No distance.
- **#118, WFI10 (edge):** still the edge flag. The scan peak of 6.5σ does not beat its null maximum of 6.7. No distance.

One of nine gained a distance. Per-object evidence and reasons are in `results/run2/flagged/summary.json`, with
each curve scan and astrometry run beside it. The catalogue, field page and counts are unchanged. Frame arrays
were deleted.

## 2026-12-14 · Light curves for the 15 brightest

I fixed the rules in `pipeline/lightcurve.py` (commit 2064087) before measuring any object:

- **Sample:** the 15 objects brighter than F146 26 in `results/colors.json`. That is 13 westward tracks plus P1 and P2.
  The roadmap said 13; the two eastward bodies also qualify.
- **Bins:** 4 frames per bin.
- **Template:** a masked median of all of a filter's frames.
- **Yardstick:** 8 planted constant movers with the object's own flux.
- **Variation:** the object's χ² must exceed the largest of the 8 plants' χ².
- **Periods:** fitted only where both 4 h blocks vary.

Re-cut 40 px boxes for 11 detectors on the cloud container's CPU with the new `pipeline/recut.sh`.
`flagged_distances.sh` now uses the same step, and its WFI03 output is byte-identical.

**One change after the first test.** On #1, most bins came back empty. A 3 px aperture over 4 frames
nearly always held a pixel masked in all four. Masked pixels cover 2–14% of the area, on and off the track alike.
I replaced the aperture with a weighted Gaussian fit at fixed centre and width, which gives masked pixels zero
weight. Plants get the same measurement. I had seen #1's χ² values when I made the change. No rule or threshold moved.

**Result.** Seven objects vary in F106 and in F158: #1, #2, #3, #5, #8, #9 and #10. Peak-to-peak swings are
0.2–0.6 mag. #7 varies in F146 and F158, and P1 in F158. Six are steady: #4, #6, #11, #12, #14 and P2.

The variable ones are mostly the brightest, so I checked for artefacts after the verdicts:

- **Centre drift:** at most 0.1 px per block, except #1 in F158 at 0.34 px. Free-centre fits swing as much or more.
- **Reference stars:** binned the same way, they vary by a median of 0.03–0.11 mag peak to peak.
- **Same detector:** objects on one detector move independently. #5 and #9 on WFI07, and #8 and #10 on WFI09,
  change in opposite directions.

None of these checks changed a verdict.

**Caveats:**

- #1's F158 verdict leans on one bin 0.53 mag bright.
- P2's last F158 bin is 1.9 mag off. Its plants scatter more still, so it is not called variable.
- **Periods are exploratory.** The best sine periods are 6.1–10.8 h, and each object's next strongest peak lies
  near half its best period, which points to aliasing. A double-peaked body spins at twice the sine period.

**Colours.** The variable seven scatter about twice as much in the colours involving F146: rms 0.24 against
0.12 mag. Spin taken for colour would do this. Seven against eight objects is too few to settle it.

**Found along the way.** `pipeline/colors.py` copied its helpers out of `photometry_check.py`, but they had moved
to `pipeline/aperture.py`, so the script failed on start. It now imports them. On the two WFI07 objects it
reproduces the saved F106 and F158 magnitudes to 0.001 mag.

Outputs are `results/lightcurves.json` and `results/lightcurves.png`. Frame arrays were deleted.

## 2026-12-14 · Neptune Trojans, from one night

This tests 13 objects: the field page's 12 near-Neptune objects plus #75. It uses `pipeline/neptune_2027.py`.

A one-night fit gives distance and the heliocentric velocity across the line of sight. The sideways speed alone
sets a floor under the orbit's size: a ≥ 1/(2/r − v_t²/GM). A Trojan needs a ≈ 30.07 AU (29.7–30.4 allowed).

**Rules, and what changed while writing them.**
- My first version scanned only the 1σ distance interval. It called all 13 "ruled out".
- I widened the scan to every distance with χ² within 9 of the minimum, using each fit's saved curve.
  "Ruled out" means the floor exceeds 30.4 AU at all of those distances. "Disfavoured" means a Trojan size fits
  only outside 1σ.
- I made this change after seeing the first output, because a 1σ interval is too narrow for an exclusion.
  It made the test more permissive. Five objects moved from "ruled out" to "disfavoured".

**Checks.**
- Sideways speed against circular speed for all 107 distances: 1.19× circular at 20–35 AU, 0.97× at 42–48 AU,
  0.71× beyond 48 AU. Bodies inside 35 AU must be near the perihelion of eccentric orbits, and bodies beyond
  48 AU near aphelion. So the trend is expected.
- Distance errors move the speed by only about 0.2 km/s per AU. Roman's own motion points mostly along this line
  of sight: 27.4 of its 29.8 km/s.
- Every sampled orbit, run back to the F158 time, lands within 0.4″ of the measured position.
- My first Kepler solver diverged for orbits near escape speed. It put #64 and #75 off by up to 180°. It now
  keeps Newton's method inside a bisection bracket, and the bound samples stop at 98% of escape speed. Against
  numerical integration on 300 random orbits over a year, the worst difference is under 1 km.
- The first exposure screen counted the second half of this same night, plus darks, as "later" data. It now
  starts at 07:30 UTC on 1 October and skips darks.

**Result.**
- Ruled out (8): #1, #23, #27, #29, #38, #56, #64, #73.
- Disfavoured (5): #6, #20, #42, #51, #75.
- The Trojan-sized orbits left for those five have e = 0.33–0.97 and i up to 42°. As far as I know, the known
  Neptune Trojans all have e below about 0.2. I report this beside the verdicts; it is not a rule.
- One night already argues that none of the 13 is a Neptune Trojan.

**Where to look.**
- 2027 windows, Sun angle 54–126°: 17 March–28 May and 19 September–29 November.
- All bound orbits spread over 1.6–7.5° by mid-window, depending on the object. The spread comes mostly from the
  distance range and the unknown radial velocity.
- The manifest, to 8 December 2026, has no later science exposure within 0.6° of any allowed position.

**Also changed.** `pipeline/curve_scan.py` now saves `theta`, the cutout centre it is measured from, and the χ²
curve. #75's scan was rerun, and every earlier field is identical.

## 2026-12-16/17 · Could any track be a known body on a poorly known orbit?

The roadmap item: "A ranked list of possible associations with uncertainties", starting from the 2020 KO54
ambiguity. The first JPL check (`known_objects.py`) compared nominal positions only. A body with a short arc can
be in the field while its nominal position is degrees away.

**Three tools, built in this order.**
- `pipeline/known_orbits.py`, covariance clouds. TNOs and Centaurs (9,653) were screened on orbit plane, sky
  motion and along-track reach (317 left), then each JPL covariance was sampled 100,000 times and propagated. It
  ran, but it failed as a decider. 175 of the 317 had no usable covariance (106 none, 69 not positive definite;
  mostly 1-day and few-week arcs). For the rest, the "chance" baseline could not separate tracks lying along one
  cloud's streak. The 101 near-field main-belt bodies match no track within 120″ and 0.15″/h, even with their
  full covariances. That part stands.
- `pipeline/link_orbits.py`, an n-body joint fit. It uses REBOUND IAS15 with the Sun (plus inner planets) and
  the four giants, positions from DE440s, MPC OBS80 observations with site positions, and our three Roman
  positions at 0.05″. Checked against JPL Horizons on our night: 2010 RF43 0.027″, 2002 GB10 0.04″, 2001 QR322
  0.2″ (that one is the orbit solution, not the force model; DE440s changed nothing).
- `pipeline/rangelink.py`, ranging. It needs no covariance. Our fit fixes each track's position and rate; its
  distance range and the unknown radial velocity span a grid (41 × the fit's distances). Each grid orbit is run
  back to a body's MPC observation times (two-body about the barycentre). The best one starts a six-parameter
  fit to everything. If no orbit through the track passes through a body's archived positions, the body is not
  the track, whatever its catalogue orbit says.

**Control first** (`pipeline/link_control.py`, `results/link_control.json`). I took 13 well-observed TNOs within
12° of the field, cut each one's archive to a 28-day window (two windows where possible, 22 trials), and planted
a track at JPL Horizons' own position for it on our night. Horizons' position is independent of our model; it
differs from it by 0.01–0.11″.
- All 22 planted tracks were recovered: our positions fit within 0.074″.
- Night-binned Δχ²: 0.07–12.7 in 21 trials, 21.5 in one.
- False links to real tracks (other bodies) came only from one-night arcs: 11, 1 and 5 links in three trials.
  Arcs of 2 or more nights gave none in 19 trials, about 2,200 body–track tests.

**Night binning, a change made after seeing KO54.** KO54's 15 positions are 5 nights × 3. Within a night they
agree to about 0.005″, so they behave like one position and rate per night, not 3 independent points. With
0.15″ per point, its best link (track #20) had Δχ² = 11.5 (p = 0.07). So I added a night-binned test
(`link_orbits.nightly`): night means per coordinate, with a per-night error from the catalogue-only fit (at
least 0.03″; 0.1″ for 3 nights or fewer). I ran the control again with it before judging any real pair. The
thresholds come from the control: link below 16.8 (p > 0.01 on 6 dof), tension 16.8–36, rejected above.

**2020 KO54 and track #20 (WFI05).**
- The joint orbit fits our three positions to 0.02–0.05″. It has a = 39.7 AU, e = 0.27, i = 6.3°, and puts
  #20 at 28.7 AU from Roman. That is inside #20's own Δχ² ≤ 9 range (1.5σ below its best 34 AU).
- The predicted F146 is about 25.7 (V 26.3 − 0.6). #20 measures 26.38.
- The cost falls on the DECam nights: their night means must move by ±0.14″ in RA in a smooth pattern. The
  catalogue alone fits them to 0.032″ rms. Night-binned Δχ² = 30.3 (p = 3.5 × 10⁻⁵ on 6 dof), above every
  planted value (largest 21.5).
- Every other track fails by far more (Δχ² 70–150 on all points).
- Verdict: in tension. Not claimable, not excluded.
- A test: if #20 is KO54, Roman would see it at RA 308.83°, Dec −18.85° on 22 April 2027 and RA 306.13°,
  Dec −19.63° on 24 October 2027. That is 12–16′ from where KO54's own orbit puts it.

**The full search** (`pipeline/rangelink.py`, then `pipeline/known_links.py`; `results/known_links.json`).
- Bodies: every TNO and Centaur with orbit code 4 or worse, screened on reach (codes 4–7 only), distance and
  brightness. That left 3,621 bodies and 63,848 body–track pairs. MPC observations were fetched one designation
  per call (the API's limit). 19 bodies had fewer than 2 usable observations.
- Ranging (two-body) passed 618 pairs to the n-body fit: 57 "link", 34 "tension", the rest rejected.
- None of the 57 links means anything. They come from 14 bodies, and 9 of those link 3–12 tracks each.
  - Arcs of 2–3 nights at 0.1″: 52 links.
  - 1995 FB21: 5 nights, but 1995 astrometry good only to about 1″ per night. It links 5 tracks, and all of
    them are 1.8–6.1 mag fainter than its H predicts.
  - The median brightness difference over all 57 links is 1.8 mag. Only 2002 PL153 ↔ #8 (2 nights) links a
    single track within 1.5 mag, and #8 is 1.1 mag brighter than predicted.
  The control saw no false links from 2-night arcs in 6 trials; here 2-night arcs link many tracks. The
  difference is probably the 0.1″ per-night error I assume for short arcs; old 2-night arcs are worse.
- Tension, with brightness consistent:
  - 2020 KO54 ↔ #20: Δχ² 30.3, F146 0.7 mag fainter than predicted. KO54's other 39 tracks are rejected
    (Δχ² 79 and up).
  - 2004 LX32 ↔ #5 (WFI07): Δχ² 22.9, 0.6 mag fainter than predicted. LX32 has 7 positions on 5 nights in
    2004, scatter 0.32″ per night. The joint orbit is a = 56 AU, e = 0.30, i = 3.1°; our positions fit within
    0.17″. Its other 17 tracks are rejected (Δχ² 69 and up).

**Verdict for the roadmap item.** No Blink track can be identified with a catalogued body. Two pairs are left in
tension and are worth a 2027 look: KO54 ↔ #20 (prediction above) and LX32 ↔ #5 (not yet computed). The
weak-arc flag should also catch bodies that link several tracks, and imprecise arcs. That change and the
RESULTS/roadmap text are next. They are not done yet.

**Environment.** Added jplephem 2.22 to `work/env` and DE440s (`work/ephem/de440s.bsp`, sha256 c1c7feea…49f2,
from ssd.jpl.nasa.gov). The container restarted during the first ranging run, so `rangelink.py` now
checkpoints each body to `<out>.partial.jsonl` and resumes from it.
