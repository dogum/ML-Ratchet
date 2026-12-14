# Results

## Neptune Trojans? · the 13 near Neptune's distance · 14 December 2026

**None of the 13 looks like a Neptune Trojan.** Eight are ruled out at 3σ by one night's data alone. The other
five could share Neptune's orbit size only at distances outside their 1σ interval, and only on orbits with
eccentricity 0.33–0.97. As far as I know, the known Neptune Trojans all have e below about 0.2.
Script: [`pipeline/neptune_2027.py`](pipeline/neptune_2027.py). Data: [`results/neptune_2027.json`](results/neptune_2027.json).

The 13 are the field page's 12 near-Neptune objects (26–35 AU, upper limit under 42 AU) plus #75, which gained
its distance today. One night measures each object's distance and its heliocentric velocity across the line of
sight, but not its radial velocity. The sideways speed alone sets a floor on the orbit's size:
a ≥ 1 / (2/r − v_t²/GM). A Trojan has a ≈ 30.07 AU; 29.7–30.4 AU is allowed here. The test runs over every
distance where the parallax fit's χ² stays within 9 of its minimum (about 3σ).

| Verdict | Objects | Floor on a, across the 3σ distances |
|---|---|---|
| Ruled out (floor above 30.4 AU at every distance) | #1, #23, #27, #29, #38, #56, #64, #73 | 31.5–147 AU |
| Disfavoured (Trojan size only outside 1σ) | #6, #20, #42, #51, #75 | 27.7 AU and up |

Distance errors barely move the sideways speed. Seen from Roman, 27.4 of its 29.8 km/s points along this line
of sight, so a 1 AU change in distance changes the speed by only about 0.2 km/s. Every sampled orbit reproduces
the measured F158 position to within 0.4″. The Kepler propagation agrees with numerical integration to under
1 km on 300 random test orbits.

**Where to look in 2027.** Roman sees this field with the Sun 54–126° away from 17 March to 28 May and from
19 September to 29 November 2027. On 24 October, all bound orbits for an object spread over 1.6–6.1° of sky,
depending on the object. The spread comes mostly from the distance range and the unknown radial velocity.
Trojan-sized orbits for #6, #20, #51 and #75 fall within 0.001–0.53° of one point each. The JSON gives centres
and radii for both windows.

**Existing data.** The bucket manifest (to 8 December 2026) has no science exposure after this night pointed
within 0.6° of any allowed position.

## Light curves · the 15 brightest · 14 December 2026

**Seven of 15 objects brighter than F146 26 change brightness in both 4-hour blocks.** Peak-to-peak swings
reach 0.2–0.6 mag. The method and decision rules were written into [`pipeline/lightcurve.py`](pipeline/lightcurve.py)
before any object was measured. One measurement change followed the first test on #1, because
bins came back empty: see the [notebook](NOTEBOOK.md). Data: [`results/lightcurves.json`](results/lightcurves.json),
figure: [`results/lightcurves.png`](results/lightcurves.png).

Each filter's frames were binned in groups of four, about 0.35 h per bin. That gives 6 bins over 2 h in F146 and
12 bins over 4 h each in F106 and F158. The yardstick was eight constant movers with each object's own flux,
planted 10–22 px beside its track in the same cutout. An object varies in a filter if its χ² against a constant
exceeds the largest of its eight plants' χ². The plants scatter far more than their pixel weights predict:
residual star light and cosmic rays affect a 4-frame stack. The test is strict.

| Object | Detector | F146 AB | Varies in | F106 p2p | F158 p2p | Best sine period |
|---|---|---:|---|---:|---:|---:|
| #2 | WFI08 | 23.81 | F146, F106, F158 | 0.17 | 0.26 | 10.8 h |
| #1 | WFI14 | 23.92 | F106, F158 | 0.29 | 0.72 | 9.3 h |
| #5 | WFI07 | 24.40 | F146, F106, F158 | 0.56 | 0.55 | 6.8 h |
| #9 | WFI07 | 24.74 | F146, F106, F158 | 0.55 | 0.27 | 6.6 h |
| #3 | WFI17 | 24.77 | F146, F106, F158 | 0.30 | 0.41 | 6.8 h |
| #8 | WFI09 | 25.22 | F146, F106, F158 | 0.54 | 0.53 | 6.1 h |
| #10 | WFI09 | 25.60 | F146, F106, F158 | 0.22 | 0.43 | 9.3 h |

Two more vary in some filters but not both 4-hour blocks: #7 in F146 and F158, and P1 in F158.
Six show no variation: #4, #6, #11, #12, #14 and P2.

What argues against an artefact:

- **Centring.** In each bin the free-fit centre stays within 0.1 px of the predicted track. The exception is #1
  in F158, at 0.34 px. A 0.1 px offset changes the flux by under 1%. Free-centre fits give equal or larger swings.
- **Frame-to-frame sensitivity.** The 15–16 reference stars in each box, binned the same way, vary by a median of
  0.03–0.11 mag peak to peak, noise included.
- **A shared cause.** Two objects on the same detector move independently. On WFI07, #5 brightens through the
  F106 block while #9 fades. On WFI09, #8 fades in F158 while #10 brightens.

Limits:

- #1's F158 verdict rests partly on one bin 0.53 mag bright, the bin where its centre moved most. Treat it as uncertain.
- P2's last F158 bin is 1.9 mag off. Its plants scatter even more, so it does not count as variation.
- **Periods are exploratory.** The best single-sine periods fall between 6.1 and 10.8 h. Each object's next strongest
  peak lies near half its best period, which points to aliasing. The blocks are separated by 1.8 h gaps, and a
  free mean per filter absorbs the colour. An elongated body shows two maxima per turn, so its spin period would
  be about twice the sine period: roughly 12–22 h. All seven sine fits beat their plants' best fits by a factor
  of 8 or more in Δχ².

**Colours.** The seven variable objects scatter about twice as much in the colours involving F146: 0.24 mag rms in
F106 − F146 against 0.12 for the eight steady ones. Their median F106 − F158 is also 0.17 mag bluer (−0.26 against −0.09). The three filters
were taken hours apart, so spin can masquerade as colour. This supports spin as the cause of the odd F146
colours in [results/colors.json](results/colors.json) (r = −0.66 between the two F146 colours), but 7 against 8
objects is too few to settle it.

## Run 3 · all 18 detectors

**115 of 118 eligible westward tracks returned (97.46%).** The field passed the
[preregistered 95% test](PREREG_run3.md). None of the earlier 118 was excluded for leaving
the detector. The 117 westward and 24 eastward confirmations include both earlier eastward
tracks (P1 and P2). The remaining **24 tracks without a Run 2 counterpart** comprise two
westward and 22 eastward signals. They require follow-up to establish identity.

[Inspect the map, tracks and controls](pages/review/index.html) · [Field summary](results/run3/summary.json)
· [Track catalogue](results/run3/catalog.csv) · [All Run 2 decisions](results/run3/recovery.csv)

Each detector used 23 registered F146 frames, with 48 F106 and 48 F158 exposures available
for confirmation. The reference epoch is 2026-09-30 17:24:54.276 UTC. Depending on detector orientation,
the grid has 187–193 westward and 2,451–2,459 eastward paths per starting pixel. The archived reports contain
candidate, vetting, later-frame and injection records, including rejected tracks.

| Timing | Direction | Peaks at ≥6.5σ | Passed vetting | Passed confirmation |
|---|---|---:|---:|---:|
| Real | West | 164 | 135 | 117 |
| Real | East | 789 | 155 | 24 |
| Shuffled | West | 33 | 16 | 3 |
| Shuffled | East | 370 | 57 | 0 |

### Earlier westward tracks missed

| Run 2 ID | Detector | Run 2 F146 AB | What the saved measurements show |
|---|---|---:|---|
| #57 | [WFI14](results/run3/wfi14.json) | 27.21 | A grid peak at (750, 2650) reached 8.86σ. Its central template pixel was invalid, so it failed vetting. |
| #99 | [WFI09](results/run3/wfi09.json) | 28.44 | No retained peak within ±3 pixels on both axes. The peak list alone gives no subthreshold score. |
| #109 | [WFI02](results/run3/wfi02.json) | 28.25 | The [local recheck](results/run3/wfi02_checks.json) reached 5.72σ, below 6.5σ. |

The two additional westward tracks were at (770, 2544) on WFI05 and (1784, 1194) on WFI06.
Their F146 magnitudes are 28.24 ± 0.37 and 28.13 ± 0.17 AB. Their later scores are 8.10σ and
8.36σ. The field test measures retention of earlier objects. It cannot establish an overall
gain in depth by itself.

### What happened in the shuffled control

All three shuffled passes are included in the table above. In a follow-up check, we compared
the winning straight-line trial for each pass with the nearest confirmed westward path at
the later exposure times. Each came within a pixel of a bright earlier object. The agreement
could arise from light from the real object in the confirmation stack. One shuffle per detector
and these overlaps limit what can be inferred about the false-alarm rate.

| Detector | Shuffled pixel | Later score | Closest real path | Exposures within 1 px of that path |
|---|---|---:|---:|---:|
| WFI08 | (699, 3266) | 27.61σ | #2 | 17 / 96 |
| WFI09 | (1065, 661) | 48.10σ | #8 | 45 / 96 |
| WFI14 | (2261, 2104) | 29.42σ | #1 | 12 / 96 |

### Sensitivity and counts

Each detector had 150 westward injections at F146 AB 26.5–29.0 and 50 eastward at AB 24–28.
The peak search recovered 1,792 / 2,700 westward and 882 / 900 eastward injections. The two
fractions cover different brightness and speed ranges. They stop at the peak stage, before
vetting and confirmation.

| Direction | Speed (px/h) | Found | Planted |
|---|---:|---:|---:|
| West | 0–4 | 640 | 1,000 |
| West | 4–8 | 896 | 1,330 |
| West | 8–12 | 256 | 370 |
| East | 20–40 | 473 | 478 |
| East | 40–60 | 409 | 422 |

All 18 westward curves bracketed 50% recovery, from 28.03 to 28.25 AB, with a median of
**28.17 AB**. Only WFI10 (27.75) and WFI16 (27.67) bracketed half recovery eastward.
The other 16 have no measured eastward crossing. The revised plant profiles and per-detector
curves differ from the earlier single-detector calibration. The predicted 0.1–0.2 magnitude
gain has not been demonstrated by a like-for-like comparison.

Using each detector’s westward curve, the count slope is **α = 0.404** with a profile
likelihood interval of 0.362–0.447 (Δ log likelihood of 0.5). Counts rise by about **2.54×**
per magnitude. The fit uses 114 westward tracks in 23.5 ≤ F146 AB < 28.4. Three were fainter.
The interval holds the measured efficiencies fixed. Uncertainty in those curves and losses
after peak detection are outside the fit.

### Eastward signals and catalogue associations

- Of 24 eastward signals, 21 had interior distance maxima between 2.08 and 5.83 AU from Roman.
  Three reached the 2 AU boundary, one on WFI05 and two on WFI07. Nine velocity refinements
  touched the ±0.6 px/h limit on at least one axis. Two vetted speeds exceeded the original
  grid’s 60 px/h maximum. These flags can overlap. Trial distances do not establish orbits.
- Three eastward tracks lack reliable magnitudes. Two have a later filter below 3σ despite
  passing the combined test. The [CSV](results/run3/catalog.csv) keeps the scores, missing
  values, best trials and boundary flags. Each detector report has the full distance scans.
- One track lay within 8″ of a nominal JPL prediction. WFI04 (3470, 914) was 4.16″ from
  810876 (2021 HX17). Its declination rate was +0.91″/h, while JPL gave −2.48″/h.
  The [motion check](results/run3/motion.json) argues against an identification. No other
  track met the position criterion. Predictions have uncertainties, and the absence of
  a positional association cannot establish a discovery.

## Run 3 · GPU comparison

Each GPU reproduced its host's full WFI07 significance map and the 12 archived Run 2 candidate
records exactly. The [two CPU maps](results/wfi07_hosts.json) differ at a single pixel by 1.19 × 10⁻⁷σ.
Times measure the search only. Acquisition, setup, vetting and confirmation are separate.

| Environment | CPU | GPU | Speedup | Within-host RMS |
|---|---:|---:|---:|---:|
| [Apple M1](results/wfi07_cpu.json) · [Metal](results/wfi07_metal.json) | 88.09 s | 51.64 s | 1.71× | 0σ |
| [Colab](results/wfi07_colab_cpu.json) · [NVIDIA L4](results/wfi07_cuda.json) | 157.80 s | 57.41 s | 2.75× | 0σ |

## Run 3 · original two-detector pilot

Before the remaining field ran, WFI07 and WFI02 recovered 11 of 12 earlier westward tracks
(91.7%), both earlier eastward tracks and five additional eastward signals. None of the 55
shuffled peaks survived confirmation. These two detectors were selected for specific checks.

| Detector | West recovered | East confirmed | Shuffled confirmations | West plants | East plants | West 50% AB |
|---|---:|---:|---:|---:|---:|---:|
| WFI07 | 9 / 9 | 2 | 0 | 105 / 150 | 49 / 50 | 28.19 |
| WFI02 | 2 / 3 | 5 | 0 | 108 / 150 | 50 / 50 | 28.25 |

Both eastward injection sets are above 50% throughout the measured range. Depth by speed and
individual planted movers are in the detector files. [Inspect the stacks and curves](pages/review/index.html).

### WFI02 · Colab L4

[WFI02](results/run3/wfi02.json) recovered #31 and #100. It also found P1 and P2, with combined
later scores of 89.53σ and 91.96σ. Their best curved-track trial distances from Roman were 5.83
and 3.29 AU. Those values are search parameters. Use the separate Run 2 astrometric fits for physical
inference. The three other eastward signals are distinct from the earlier positions and from one another.

| Eastward pixel (x, y) | F146 AB | F106 σ | F158 σ | Combined σ | Best trial from Roman, AU | Nearest JPL, arcsec |
|---|---:|---:|---:|---:|---:|---:|
| 2336, 2597 | unavailable | 57.90 | 65.53 | 87.44 | 3.16 | 100.76 |
| 3120, 486 | 25.98 | 28.31 | 33.51 | 43.83 | 3.05 | 52.22 |
| 151, 1696 | 26.94 | 19.19 | 17.37 | 25.88 | 2.82 | 161.09 |

At (2336, 2597) the fitted velocity correction hit its limit and the fixed 3 px aperture contained
12 pixels with no valid coverage. Its magnitude stays missing. A [post-run check](results/run3/wfi02_checks.json)
also found that **#109 missed the 6.5σ peak cut**. Its strongest score over 191 paths and a ±3 px box
was 5.72σ, even allowing all positive stack weights. The third westward peak, rejected in vetting,
was at (2034, 3864), far from #109. The two recovered tracks reproduced their full-grid scores to
within 0.00001σ. This check diagnoses the miss without identifying which change caused it.

### WFI07 · Apple M1

[WFI07](results/run3/wfi07.json) passed the [CPU / Metal comparison](results/wfi07_metal.json)
with zero RMS difference. The new search recovered all nine Run 2 westward tracks on this detector.
Two additional eastward signals passed the preregistered tests. The search recovered 105 of 150
westward injections and 49 of 50 eastward ones. The fitted westward 50% point is F146 28.19 AB.
The eastward sample never fell to 50% within the tested range.

| WFI07 | Peaks | Vetted | Confirmed |
|---|---:|---:|---:|
| West | 13 | 9 | 9 |
| East | 107 | 21 | 2 |
| Shuffled west | 3 | 1 | 0 |
| Shuffled east | 42 | 5 | 0 |

At pixel (1386, 1040) the combined later-frame score is 44.03σ. At (1880, 2037) it is 6.36σ,
with only 2.14σ in F158 alone. Both scans peak at the 2 AU lower boundary and at a velocity
refinement limit. Their distances are unresolved. The stronger signal refines to 60.7 px/h,
just beyond the 60 px/h grid. Neither has a nominal JPL match within 8″. These tests alone cannot
establish an orbit or a discovery. Zero confirmations in one shuffle leaves substantial uncertainty
about the false-alarm rate. The [full field](results/run3/summary.json) had three westward control passes.

## Run 2: the whole field (18 detectors), program 1083, 2026-09-30/10-01

- Search, same rules on every detector: 150 peaks ≥ 6.5σ; 134 pass vetting; **118 confirmed** in the later
  F106 and F158 frames; 7 left the detector before the later frames; 9 did not reappear.
  Significance scale 0.947–0.980 on every detector (none more than 5% from WFI07's 0.962).
- Mirrored control: 70 peaks; 55 on real westward movers, 15 off them; 5 of those pass vetting;
  all 5 went through confirmation and **2 reappeared** (both on WFI02): real bodies drifting east (table below).
- Parallax distances (Roman's acceleration makes the drift speed up overnight by an amount ∝ 1/distance): 107
  measured; the 5–15 AU reading of the drift ruled out at ≥ 3σ for 78, at 2–3σ for 18, undecided for 11.
  11 objects flagged and given no distance (1 edge, 9 faint at one stop, 1 inconsistent). Middle half 33.8–53.2 AU, median 41.7 AU.
  25 objects' intervals exclude their circular-orbit distance by > 3 AU (14 nearer, 11 farther). Object 1 is
  27 AU (25–30) by parallax against 43 AU by the circular rule.
- Check of the parallax method: copies of every object planted at 8, 20 and 45 AU into its own cutouts and measured
  blind: median recovered/true 1.005, 0.999, 0.996; 259 of 318 true distances inside the 1σ interval (81%).
  Cross-track residuals (a null test) have pull RMS 0.84.
- 12 objects have a best distance of 26–35 AU with the interval ending below 42 AU. Neptune's L5 point, as Roman saw it that
  night, is 0.2° from the field centre and falls on WFI12 (results/geometry.json).
- Brightness (`results/photometry_check.json`): total F146 magnitudes from aperture photometry (3 px radius, corrected to
  the 13 × 13 px box with the median of 844 stars, 0.910) on F146 stacks whose median template
  leaves out the frames in which the object is within 5 px (keeping at least the 6 frames with it farthest away).
  Check: a fake mover planted 12 px beside each object comes back at 0.997 ± 0.012 of its flux this
  way, 0.82 with the plain median template; the fakes' scatter is 1.7 × the pixel-weight error, so
  magnitude errors are scaled by that. The search's own magnitudes read **0.29 mag faint** (median of 43
  objects at search magnitude 26.8–27.8): its median template keeps part of each slow mover's own light
  (18% median), and its 4σ per-pixel clip caps bright objects (up to 1.9 mag, object 2).
- Zero points (`results/zeropoints.json`, `pipeline/zeropoints.py`): runs 1 and 2 used 26.977 for 1 DN/s on every
  detector. Each frame's own photometry keywords give 26.95–27.36 in F146. The sky checks them: in DN/s it
  varies 8% between detectors, times each detector's conversion it agrees to 1%. Total magnitudes use them and run
  23.81–28.56. The conversion keywords carry about 6% uncertainty each.
- Completeness on the real objects' scale: found plants brighter than 27.6 read 0.64 mag faint
  (186 plants; `results/run1/plant_photometry.json`), real objects 0.29. Detection depends only on the
  measured signal, so a real object is found as often as a plant 0.35 mag brighter in true flux; with WFI07's
  zero point that is +0.40 mag from planted to AB. Other detectors differ by their zero point and noise:
  **50% at F146 28.28** (AB, field median; 28.22–28.31), against 27.85 in planted magnitude.
- Surface density: 118 objects in 0.275 deg², about 430 per deg² to F146 ≈ 28.3.
- Count slope (`results/count_slope.json`), N(<m) ∝ 10^(α m), completeness-corrected maximum likelihood on total
  magnitudes 23.5–28.4 (115 objects): **α = 0.36 (0.32–0.40)**;
  0.34 over 23.5–27.6, 0.37 over 25.5–28.4, 0.32 over 26.0–28.4; completeness per detector. JWST measured 0.29
  (Eduardo et al. 2026). A first fit gave 0.76 (0.69–0.83): it used the search's magnitudes with the plants'
  completeness curve, and both were off.
- Colours, first look (`results/colors.json`, `pipeline/colors.py`): F106 and F158 measured the same way, each filter
  stacked at the object's own speed then. 24 objects have errors under 0.1 mag in all three filters: F106 − F158
  median -0.11 (spread 0.11, about 0.08 beyond the errors), the Sun about −0.12. F106 − F146
  -0.12 and F146 − F158 +0.01 anticorrelate (-0.66): the F146 stack, hours from the
  others, moves both. A spinning, elongated body does that. Zero points limit any colour's zero to about ±0.08 mag.
- Object 109, flagged faint at one stop, drifts west at 1.44″/hr, faster than any circular orbit in the ecliptic can here.
  Curved-track stacking (`results/run2/wfi02/curve_scan_main.json`) finds its F158 stop at 3.2σ (scan peak 3.5σ against a
  sideways-track null of 2.9 at most): 17 (13–25) AU from the Sun, near the circular speed there, moving out of the
  ecliptic at about 2.2 km/s. A Centaur candidate on an orbit tilted at least 17°; weak, kept flagged.
- [JPL check](results/known_objects.json): none of the 118 westward or two eastward tracks within 8″ of a nominal position. See the [limits](README.md#reading-the-jpl-result).

### Bodies drifting east (confirmed mirrored peaks)

| # | Det | RA (°) | Dec (°) | F146 | F146 search | σ F146 → later | east ″/hr | across ″/hr | parallax AU from Sun |
|---|---|---|---|---|---|---|---|---|---|
| P1 | WFI02 | 303.20457 | -19.88140 | 24.89 ± 0.02 | 25.94 | 47.0 → 46.3 | 1.539 | 0.072 | 5.8 (5.4–6.3) |
| P2 | WFI02 | 303.18782 | -19.78028 | 25.05 ± 0.02 | 26.13 | 38.6 → 7.5 | 2.149 | -0.400 | 4.1 (3.9–4.4) |

Drift from the F146 and F106 stops, 4.9 h apart. Distances by curved-track stacking (`pipeline/curve_scan.py`): for
each trial distance the parallax model, fitted to the F146 and F106 stops, predicts the F158 positions; the F158
frames are stacked along that curved track, and the distance that lights the stack up starts a fit to all three
stops (`results/run2/wfi02/curve_scan_mirror.json`; 60 sideways tracks give the null, 99th percentile ≤ 2.0σ).
P1 crosses the line of sight at 13.3 km/s, faster than a circular orbit at 5.8 AU (12.3): an
eccentric orbit, inside its semi-major axis, like a Centaur's or a comet's; about 2 km across for albedo 0.04.
P2 crosses at 13.2 km/s, slower than circular at 4.1 AU (14.7), on a line of sight 178° from Jupiter,
where Hildas sit near the far end of their orbits: probably a Hilda, about 0.7 km across for albedo 0.05. Its F158
stop, under 2σ on the straight-line track, is 50σ on the curved one. (Sizes assume V = F146 + 0.5.)

### Catalogue (retrograde movers, numbered by the search's brightness order)

Positions at 2026-09-30T17:24:54 UT (middle of the F146 run), from each frame's Gaia-fitted WCS. "F146" is the total
magnitude with its error; "F146 search" the search's own value. "Circular" assumes a circular orbit in the ecliptic
(far reading); "parallax" is heliocentric distance with its 1σ interval, or the flag.

| # | Det | RA (°) | Dec (°) | F146 | F146 search | σ F146 → later | west ″/hr | across ″/hr | circular AU | parallax AU |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | WFI14 | 302.93140 | -19.81146 | 23.92 ± 0.01 | 25.44 | 52.8 → 90.2 | 0.829 | 0.010 | 43.0 | 27 (25–30) |
| 2 | WFI08 | 303.43270 | -19.99346 | 23.81 ± 0.01 | 25.50 | 52.2 → 104.0 | 0.821 | -0.023 | 47.2 | 56 (46–75) |
| 3 | WFI17 | 302.75333 | -19.82923 | 24.77 ± 0.01 | 25.75 | 48.4 → 87.1 | 0.781 | 0.013 | 46.3 | 37 (28–52) |
| 4 | WFI01 | 303.13550 | -19.95685 | 24.75 ± 0.02 | 25.92 | 46.2 → 78.9 | 0.809 | 0.011 | 45.3 | 41 (36–48) |
| 5 | WFI07 | 303.50709 | -20.10835 | 24.40 ± 0.01 | 25.93 | 49.8 → 90.8 | 0.829 | 0.002 | 45.6 | 54 (43–75) |
| 6 | WFI12 | 303.13063 | -19.65705 | 25.12 ± 0.02 | 25.94 | 47.8 → 79.2 | 0.961 | 0.084 | 36.0 | 33 (30–37) |
| 7 | WFI03 | 303.18194 | -19.66522 | 24.95 ± 0.02 | 26.04 | 45.3 → 80.6 | 0.809 | 0.001 | 47.1 | 39 (33–49) |
| 8 | WFI09 | 303.48141 | -19.79261 | 25.22 ± 0.02 | 26.06 | 42.8 → 81.5 | 0.896 | 0.032 | 42.7 | 44 (38–50) |
| 9 | WFI07 | 303.44538 | -20.15622 | 24.74 ± 0.01 | 26.11 | 47.6 → 81.3 | 0.846 | 0.042 | 44.3 | 77 (52–94) |
| 10 | WFI09 | 303.47372 | -19.81702 | 25.60 ± 0.03 | 26.21 | 39.9 → 71.0 | 0.869 | -0.028 | 44.6 | 64 (51–85) |
| 11 | WFI16 | 302.76484 | -19.98644 | 25.39 ± 0.03 | 26.27 | 39.7 → 62.3 | 0.796 | -0.065 | 44.5 | 36 (31–43) |
| 12 | WFI15 | 302.94919 | -19.63217 | 25.55 ± 0.03 | 26.28 | 40.7 → 65.1 | 0.855 | 0.066 | 41.8 | 39 (34–45) |
| 13 | WFI18 | 302.85888 | -19.68305 | 26.31 ± 0.06 | 26.35 | 30.1 → 40.5 | 0.765 | 0.086 | 48.1 | 41 (36–49) |
| 14 | WFI14 | 302.93826 | -19.83238 | 25.87 ± 0.04 | 26.37 | 36.1 → 57.2 | 0.595 | 0.013 | 67.6 | 52 (46–60) |
| 15 | WFI05 | 303.38160 | -19.84649 | 26.13 ± 0.05 | 26.49 | 32.3 → 41.1 | 0.849 | -0.015 | 44.1 | 46 (38–59) |
| 16 | WFI01 | 303.16737 | -19.94560 | 26.30 ± 0.06 | 26.53 | 30.1 → 43.2 | 0.801 | -0.009 | 46.0 | 43 (36–51) |
| 17 | WFI03 | 303.23066 | -19.74038 | 26.19 ± 0.05 | 26.53 | 31.3 → 42.4 | 0.816 | 0.070 | 46.7 | 53 (44–69) |
| 18 | WFI05 | 303.35640 | -19.89454 | 26.00 ± 0.04 | 26.56 | 33.0 → 47.8 | 0.867 | 0.025 | 42.8 | 48 (41–58) |
| 19 | WFI06 | 303.35101 | -19.75121 | 26.56 ± 0.07 | 26.62 | 29.1 → 32.1 | 0.953 | -0.162 | 38.1 | 66 (50–83) |
| 20 | WFI05 | 303.40906 | -19.92034 | 26.38 ± 0.06 | 26.63 | 30.9 → 40.6 | 1.028 | 0.121 | 33.2 | 35 (30–40) |
| 21 | WFI15 | 302.96254 | -19.63591 | 26.35 ± 0.06 | 26.65 | 31.3 → 44.1 | 0.829 | 0.006 | 43.8 | 44 (37–54) |
| 22 | WFI16 | 302.76311 | -19.95746 | 26.40 ± 0.07 | 26.66 | 29.4 → 35.7 | 0.821 | -0.005 | 42.5 | 36 (31–42) |
| 23 | WFI10 | 303.07572 | -19.96648 | 26.03 ± 0.05 | 26.68 | 32.6 → 44.6 | 0.829 | 0.007 | 42.9 | 34 (31–38) |
| 24 | WFI08 | 303.51198 | -20.00871 | 26.69 ± 0.08 | 26.71 | 27.3 → 33.5 | 0.849 | -0.011 | 45.1 | 47 (38–61) |
| 25 | WFI12 | 303.06057 | -19.63611 | 26.51 ± 0.07 | 26.73 | 26.8 → 29.2 | 0.815 | 0.075 | 45.7 | 43 (37–53) |
| 26 | WFI03 | 303.20629 | -19.73666 | 26.76 ± 0.09 | 26.78 | 26.8 → 30.8 | 0.917 | 0.192 | 39.3 | 63 (48–83) |
| 27 | WFI15 | 302.99244 | -19.68137 | 26.57 ± 0.08 | 26.80 | 27.5 → 34.3 | 0.826 | 0.054 | 44.0 | 33 (29–40) |
| 28 | WFI18 | 302.73908 | -19.68360 | 27.15 ± 0.14 | 26.84 | 17.7 → 15.9 | 0.913 | -0.069 | 37.3 | 44 (32–71) |
| 29 | WFI16 | 302.69121 | -20.02203 | 26.56 ± 0.08 | 26.85 | 25.1 → 32.9 | 0.825 | 0.064 | 42.1 | 32 (28–38) |
| 30 | WFI01 | 303.22085 | -19.97958 | 26.64 ± 0.10 | 26.89 | 21.8 → 25.7 | 0.755 | -0.061 | 49.5 | 41 (33–53) |
| 31 | WFI02 | 303.15786 | -19.82791 | 26.64 ± 0.08 | 26.91 | 24.1 → 37.4 | 0.869 | -0.019 | 41.6 | 64 (51–87) |
| 32 | WFI01 | 303.20601 | -20.01990 | 26.85 ± 0.11 | 26.92 | 20.9 → 26.3 | 0.815 | 0.079 | 44.9 | 43 (35–58) |
| 33 | WFI03 | 303.25218 | -19.71467 | 26.78 ± 0.09 | 26.97 | 22.2 → 31.7 | 0.816 | 0.070 | 46.7 | 53 (43–71) |
| 34 | WFI09 | 303.44230 | -19.83744 | 27.02 ± 0.11 | 26.97 | 21.7 → 17.1 | 0.829 | -0.010 | 47.5 | 55 (38–96) |
| 35 | WFI18 | 302.73930 | -19.71201 | 27.22 ± 0.13 | 26.99 | 17.9 → 22.1 | 0.854 | 0.073 | 41.0 | 44 (34–64) |
| 36 | WFI12 | 303.05194 | -19.62047 | 27.09 ± 0.12 | 27.00 | 21.0 → 25.6 | 0.983 | -0.305 | 34.7 | 61 (43–75) |
| 37 | WFI07 | 303.52559 | -20.06401 | 26.59 ± 0.09 | 27.08 | 22.4 → 25.9 | 0.649 | 0.079 | 64.0 | 60 (43–106) |
| 38 | WFI10 | 303.07016 | -19.92755 | 26.43 ± 0.07 | 27.08 | 25.0 → 30.0 | 0.829 | 0.007 | 42.9 | 32 (28–37) |
| 39 | WFI05 | 303.29823 | -19.82376 | 27.03 ± 0.12 | 27.10 | 20.4 → 24.2 | 0.934 | 0.233 | 38.3 | 55 (42–83) |
| 40 | WFI07 | 303.47403 | -20.14694 | 26.85 ± 0.10 | 27.12 | 22.6 → 32.9 | 0.841 | 0.139 | 44.8 | 55 (43–77) |
| 41 | WFI08 | 303.49185 | -19.98320 | 27.28 ± 0.14 | 27.15 | 18.7 → 18.0 | 0.861 | -0.040 | 44.2 | 42 (31–63) |
| 42 | WFI11 | 303.07627 | -19.83515 | 26.99 ± 0.11 | 27.15 | 20.2 → 18.9 | 0.975 | 0.012 | 34.4 | 27 (22–33) |
| 43 | WFI11 | 303.06119 | -19.76147 | 26.97 ± 0.11 | 27.21 | 17.7 → 19.0 | 0.846 | 0.043 | 42.4 | 34 (27–47) |
| 44 | WFI03 | 303.25714 | -19.64942 | 27.02 ± 0.11 | 27.22 | 17.5 → 15.2 | 1.084 | 0.356 | 30.0 | 25 (11–69) |
| 45 | WFI01 | 303.16395 | -20.02824 | 27.04 ± 0.12 | 27.25 | 16.4 → 12.4 | 0.731 | 0.494 | 52.2 | inconsistent |
| 46 | WFI13 | 302.91124 | -20.00156 | 26.96 ± 0.11 | 27.25 | 19.2 → 17.5 | 0.846 | 0.051 | 40.9 | 46 (33–82) |
| 47 | WFI05 | 303.40892 | -19.82781 | 27.25 ± 0.14 | 27.26 | 17.7 → 24.8 | 1.008 | 0.130 | 34.3 | 34 (28–43) |
| 48 | WFI03 | 303.19921 | -19.67771 | 27.03 ± 0.14 | 27.28 | 13.5 → 14.0 | 0.807 | 0.050 | 47.3 | 102 (36–102) |
| 49 | WFI15 | 302.97772 | -19.73990 | 27.38 ± 0.17 | 27.33 | 16.0 → 20.3 | 0.829 | 0.006 | 43.8 | 31 (25–43) |
| 50 | WFI10 | 302.98390 | -19.94479 | 26.97 ± 0.12 | 27.37 | 19.1 → 15.4 | 0.826 | 0.056 | 43.2 | 35 (27–51) |
| 51 | WFI01 | 303.20539 | -19.91634 | 27.50 ± 0.18 | 27.38 | 14.6 → 16.7 | 1.123 | 0.469 | 26.8 | 31 (25–40) |
| 52 | WFI08 | 303.46997 | -19.96048 | 27.51 ± 0.18 | 27.43 | 14.6 → 15.8 | 0.927 | 0.003 | 39.5 | 90 (44–94) |
| 53 | WFI07 | 303.45544 | -20.09652 | 27.71 ± 0.23 | 27.44 | 16.8 → 14.1 | 0.887 | 0.025 | 41.3 | 49 (33–94) |
| 54 | WFI05 | 303.34024 | -19.92214 | 27.48 ± 0.17 | 27.45 | 15.4 → 15.1 | 0.884 | 0.065 | 41.5 | 56 (36–90) |
| 55 | WFI06 | 303.34781 | -19.70303 | 27.77 ± 0.23 | 27.45 | 13.7 → 14.2 | 0.805 | 0.095 | 48.4 | 38 (28–60) |
| 56 | WFI13 | 302.87022 | -20.00339 | 27.15 ± 0.13 | 27.46 | 16.1 → 18.4 | 0.924 | 0.183 | 36.0 | 27 (23–33) |
| 57 | WFI14 | 302.88051 | -19.81995 | 27.21 ± 0.19 | 27.47 | 10.2 → 15.2 | 0.793 | -0.022 | 45.9 | 37 (28–54) |
| 58 | WFI08 | 303.47196 | -19.92479 | 27.37 ± 0.15 | 27.48 | 13.5 → 16.8 | 0.909 | -0.037 | 40.6 | 49 (36–83) |
| 59 | WFI16 | 302.69232 | -19.98021 | 27.37 ± 0.16 | 27.50 | 14.2 → 12.8 | 0.902 | 0.080 | 36.9 | 30 (22–44) |
| 60 | WFI12 | 303.07411 | -19.66208 | 27.34 ± 0.14 | 27.51 | 13.5 → 19.9 | 0.849 | -0.010 | 43.1 | 72 (49–94) |
| 61 | WFI07 | 303.44864 | -20.06806 | 27.13 ± 0.13 | 27.54 | 14.9 → 17.1 | 0.927 | 0.008 | 38.7 | 43 (32–68) |
| 62 | WFI04 | 303.35351 | -19.96914 | 27.41 ± 0.17 | 27.63 | 12.1 → 13.9 | 0.921 | 0.104 | 38.3 | 49 (34–85) |
| 63 | WFI05 | 303.38173 | -19.83429 | 27.66 ± 0.22 | 27.67 | 11.4 → 11.1 | 1.025 | 0.170 | 33.3 | 26 (19–38) |
| 64 | WFI11 | 303.10846 | -19.86507 | 27.63 ± 0.19 | 27.69 | 12.6 → 13.3 | 0.786 | 0.069 | 47.1 | 28 (22–40) |
| 65 | WFI13 | 302.88870 | -19.96389 | 27.39 ± 0.16 | 27.69 | 12.9 → 15.3 | 0.829 | 0.011 | 42.3 | 33 (24–53) |
| 66 | WFI06 | 303.43080 | -19.80123 | 27.63 ± 0.19 | 27.70 | 11.4 → 14.9 | 0.944 | 0.033 | 38.6 | 87 (53–87) |
| 67 | WFI17 | 302.77774 | -19.90458 | 27.97 ± 0.26 | 27.72 | 9.6 → 16.3 | 0.801 | 0.005 | 44.7 | 64 (41–96) |
| 68 | WFI01 | 303.22338 | -19.93274 | 27.87 ± 0.28 | 27.75 | 9.6 → 11.9 | 0.853 | -0.221 | 41.9 | 42 (28–78) |
| 69 | WFI11 | 303.05614 | -19.83002 | 27.63 ± 0.22 | 27.78 | 11.2 → 16.4 | 0.889 | 0.143 | 39.3 | 43 (32–69) |
| 70 | WFI01 | 303.17538 | -19.94053 | 27.63 ± 0.20 | 27.80 | 10.1 → 9.0 | 0.769 | 0.028 | 48.4 | 38 (25–75) |
| 71 | WFI15 | 302.94895 | -19.64751 | 27.53 ± 0.18 | 27.81 | 11.2 → 9.8 | 0.895 | 0.049 | 39.0 | 36 (26–55) |
| 72 | WFI17 | 302.74468 | -19.82744 | 27.98 ± 0.28 | 27.82 | 8.6 → 7.8 | 0.915 | 0.170 | 36.7 | 20 (16–29) |
| 73 | WFI07 | 303.51696 | -20.06612 | 27.69 ± 0.21 | 27.83 | 11.7 → 14.1 | 0.904 | -0.267 | 40.0 | 30 (24–40) |
| 74 | WFI16 | 302.79361 | -20.03789 | 27.64 ± 0.20 | 27.83 | 10.6 → 15.6 | 0.769 | 0.040 | 46.8 | 45 (32–82) |
| 75 | WFI10 | 302.98762 | -19.91604 | 27.60 ± 0.21 | 27.84 | 12.7 → 9.1 | 0.876 | -0.107 | 39.4 | faint |
| 76 | WFI11 | 303.03973 | -19.74560 | 27.86 ± 0.24 | 27.87 | 10.3 → 12.4 | 0.997 | 0.287 | 33.1 | 30 (22–43) |
| 77 | WFI17 | 302.73972 | -19.87502 | 27.89 ± 0.24 | 27.87 | 8.4 → 13.0 | 0.740 | 0.029 | 49.6 | 53 (33–106) |
| 78 | WFI04 | 303.31761 | -20.01758 | 28.19 ± 0.35 | 27.91 | 9.6 → 9.3 | 0.835 | 0.069 | 44.2 | 45 (28–96) |
| 79 | WFI07 | 303.49487 | -20.11331 | 27.40 ± 0.17 | 27.91 | 11.0 → 15.9 | 0.967 | -0.009 | 36.5 | 34 (26–50) |
| 80 | WFI17 | 302.82618 | -19.87619 | 28.07 ± 0.30 | 27.92 | 7.6 → 6.5 | 0.765 | 0.090 | 47.6 | 23 (14–83) |
| 81 | WFI12 | 303.06935 | -19.65266 | 27.98 ± 0.27 | 27.94 | 8.9 → 7.0 | 0.815 | 0.075 | 45.7 | 37 (22–94) |
| 82 | WFI12 | 303.12555 | -19.72237 | 28.23 ± 0.32 | 27.96 | 9.2 → 6.2 | 0.927 | 0.004 | 37.9 | 25 (18–44) |
| 83 | WFI05 | 303.31623 | -19.81869 | 27.65 ± 0.20 | 27.97 | 9.3 → 10.0 | 0.841 | -0.035 | 44.8 | 35 (22–83) |
| 84 | WFI11 | 303.05368 | -19.78817 | 27.89 ± 0.24 | 27.97 | 9.8 → 8.8 | 0.936 | -0.302 | 36.6 | 72 (31–72) |
| 85 | WFI12 | 303.08176 | -19.62078 | 28.18 ± 0.32 | 27.97 | 8.8 → 6.6 | 0.915 | -0.134 | 38.6 | faint |
| 86 | WFI09 | 303.54996 | -19.82245 | 28.13 ± 0.31 | 27.99 | 8.4 → 9.4 | 0.922 | 0.092 | 40.8 | 25 (19–38) |
| 87 | WFI05 | 303.36154 | -19.92262 | 28.13 ± 0.32 | 28.01 | 9.0 → 10.8 | 0.869 | -0.024 | 42.6 | 19 (15–27) |
| 88 | WFI06 | 303.35500 | -19.77825 | 28.16 ± 0.33 | 28.01 | 8.3 → 6.0 | 0.827 | 0.038 | 46.8 | faint |
| 89 | WFI18 | 302.81862 | -19.67822 | 28.15 ± 0.32 | 28.01 | 6.9 → 9.5 | 0.781 | 0.009 | 46.9 | 104 (40–104) |
| 90 | WFI01 | 303.19518 | -19.93769 | 28.10 ± 0.33 | 28.02 | 8.2 → 6.2 | 0.801 | -0.009 | 46.0 | faint |
| 91 | WFI16 | 302.74425 | -19.96198 | 27.42 ± 0.18 | 28.03 | 8.5 → 11.1 | 0.574 | -0.092 | 69.0 | 48 (48–130) |
| 92 | WFI09 | 303.48149 | -19.78758 | 27.99 ± 0.29 | 28.04 | 8.1 → 6.9 | 0.892 | -0.300 | 43.0 | 23 (17–33) |
| 93 | WFI14 | 302.99414 | -19.77545 | 28.05 ± 0.30 | 28.07 | 8.0 → 9.4 | 0.808 | -0.382 | 44.6 | 38 (25–68) |
| 94 | WFI13 | 302.86703 | -19.89767 | 27.79 ± 0.24 | 28.08 | 9.0 → 11.0 | 0.779 | -0.110 | 46.3 | 60 (34–94) |
| 95 | WFI15 | 302.94060 | -19.64433 | 27.92 ± 0.26 | 28.09 | 8.5 → 9.1 | 0.789 | 0.022 | 46.9 | 24 (18–35) |
| 96 | WFI15 | 302.91655 | -19.61957 | 28.37 ± 0.43 | 28.10 | 8.2 → 11.3 | 0.951 | 0.238 | 35.8 | 24 (19–35) |
| 97 | WFI10 | 303.09084 | -19.94577 | 27.77 ± 0.23 | 28.11 | 9.9 → 8.7 | 0.978 | -0.315 | 33.5 | 36 (26–63) |
| 98 | WFI14 | 302.87247 | -19.83378 | 28.44 ± 0.41 | 28.11 | 8.0 → 8.6 | 0.829 | 0.010 | 43.0 | 38 (27–69) |
| 99 | WFI09 | 303.52531 | -19.85068 | 28.44 ± 0.43 | 28.12 | 6.8 → 7.4 | 0.914 | -0.142 | 41.4 | 36 (23–87) |
| 100 | WFI02 | 303.21380 | -19.84376 | 27.72 ± 0.26 | 28.13 | 8.3 → 9.6 | 0.615 | -0.004 | 66.9 | faint |
| 101 | WFI05 | 303.39409 | -19.89560 | 28.18 ± 0.32 | 28.14 | 8.2 → 7.7 | 0.902 | 0.105 | 40.1 | 51 (28–87) |
| 102 | WFI11 | 303.02688 | -19.80289 | 27.89 ± 0.28 | 28.14 | 7.8 → 12.4 | 0.877 | 0.338 | 40.0 | 25 (20–35) |
| 103 | WFI16 | 302.75166 | -20.05342 | 28.15 ± 0.32 | 28.14 | 8.0 → 10.8 | 0.789 | 0.032 | 45.1 | 58 (34–96) |
| 104 | WFI07 | 303.46793 | -20.08833 | 27.80 ± 0.24 | 28.15 | 8.9 → 12.3 | 0.861 | -0.035 | 43.2 | 30 (21–49) |
| 105 | WFI12 | 303.16137 | -19.65702 | 28.27 ± 0.36 | 28.15 | 7.6 → 7.2 | 0.895 | 0.041 | 39.7 | 46 (26–92) |
| 106 | WFI10 | 303.01914 | -19.92016 | 27.63 ± 0.21 | 28.16 | 9.5 → 9.5 | 0.806 | 0.064 | 44.8 | 82 (44–98) |
| 107 | WFI03 | 303.29597 | -19.72648 | 27.90 ± 0.24 | 28.17 | 7.6 → 5.2 | 0.949 | -0.060 | 37.5 | faint |
| 108 | WFI10 | 303.04920 | -19.94792 | 28.12 ± 0.33 | 28.17 | 9.2 → 11.5 | 0.960 | 0.094 | 34.5 | 41 (27–83) |
| 109 | WFI02 | 303.22685 | -19.80276 | 28.25 ± 0.36 | 28.18 | 7.4 → 6.8 | 1.437 | 0.638 | – | faint |
| 110 | WFI10 | 302.99798 | -19.90504 | 27.78 ± 0.25 | 28.18 | 9.2 → 10.6 | 0.868 | 0.156 | 39.9 | 87 (49–87) |
| 111 | WFI15 | 302.99998 | -19.66567 | 28.22 ± 0.35 | 28.23 | 7.7 → 8.5 | 0.829 | 0.006 | 43.8 | 38 (26–72) |
| 112 | WFI16 | 302.71033 | -20.03541 | 28.56 ± 0.47 | 28.24 | 7.2 → 5.6 | 0.861 | -0.021 | 39.4 | faint |
| 113 | WFI13 | 302.96606 | -19.92771 | 27.97 ± 0.27 | 28.26 | 7.7 → 9.6 | 0.781 | 0.007 | 46.2 | faint |
| 114 | WFI04 | 303.36710 | -20.08959 | 27.90 ± 0.26 | 28.30 | 6.9 → 7.4 | 0.846 | 0.041 | 43.3 | 94 (43–94) |
| 115 | WFI14 | 302.96725 | -19.77647 | 28.11 ± 0.31 | 28.31 | 6.6 → 6.4 | 0.640 | 0.065 | 62.2 | 72 (31–115) |
| 116 | WFI13 | 302.91024 | -19.97619 | 28.10 ± 0.31 | 28.34 | 7.2 → 9.5 | 0.827 | -0.224 | 42.5 | 22 (16–33) |
| 117 | WFI10 | 303.07371 | -19.93013 | 27.98 ± 0.28 | 28.36 | 8.0 → 6.2 | 0.886 | 0.031 | 38.8 | 43 (21–96) |
| 118 | WFI10 | 303.09544 | -20.01257 | 27.99 ± 0.28 | 28.49 | 7.2 → 5.8 | 0.908 | -0.144 | 37.6 | edge |

## Run 1: detector WFI07, program 1083 ecliptic field, 2026-09-30/10-01

- Search: 191 paths × 16.7 M start pixels in 136 s. 12 peaks ≥ 6.5σ; 9 pass vetting; all 9 confirmed in the later F106 and F158 frames.
- Mirrored control: 15 peaks ≥ 6.5σ, all on real movers (objects 1 and 2, and a fast object); none from noise.
- Completeness: 50% at F146 27.85 AB from 300 injected movers, in planted magnitude (28.25 on the real objects' AB scale; see run 2).
- The field-wide [JPL check](results/known_objects.json) includes these nine.

| # | RA (°) | Dec (°) | F146 | σ F146 / F106 / F158 | west ″/hr | across ″/hr | AU (circular) |
|---|---|---|---|---|---|---|---|
| 1 | 303.50709 | -20.10835 | 25.93 | 49.8 / 63.2 / 57.7 | 0.829 | 0.002 | 45.6 |
| 2 | 303.44538 | -20.15622 | 26.11 | 47.6 / 51.6 / 57.0 | 0.846 | 0.042 | 44.3 |
| 3 | 303.47403 | -20.14695 | 27.12 | 22.6 / 24.6 / 19.1 | 0.841 | 0.139 | 44.8 |
| 4 | 303.52559 | -20.06401 | 27.08 | 22.4 / 17.3 / 17.2 | 0.649 | 0.079 | 64.0 |
| 5 | 303.45544 | -20.09652 | 27.44 | 16.8 / 9.8 / 9.5 | 0.887 | 0.025 | 41.3 |
| 6 | 303.44865 | -20.06806 | 27.54 | 14.9 / 13.6 / 9.9 | 0.927 | 0.008 | 38.7 |
| 7 | 303.51696 | -20.06612 | 27.83 | 11.7 / 9.6 / 9.6 | 0.904 | -0.267 | 40.0 |
| 8 | 303.49487 | -20.11331 | 27.91 | 11.0 / 10.5 / 11.0 | 0.967 | -0.009 | 36.5 |
| 9 | 303.46793 | -20.08833 | 28.15 | 8.9 / 8.4 / 9.1 | 0.861 | -0.035 | 43.2 |

Positions at 2026-09-30T17:24:54 UT (middle of the F146 sequence), from the frames' Gaia-fitted WCS. Distances assume circular orbits in the ecliptic.
Magnitudes in this table are the search's own values; run 2 above gives total magnitudes.
A tenth, faster object at (308, 2454) moves 2.24″/hr east and steeply across the ecliptic; most likely a main-belt asteroid, not one of the nine.

Pages: `pages/run1_report.html` (this run) and `pages/sandbox.html` (the teaching sandbox).
