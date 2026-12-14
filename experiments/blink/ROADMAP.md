# Blink: where it stands, where it could go

As of 2026-12-14. [Open the star chart](pages/roadmap/index.html). Generated from `pages/roadmap/roadmap.json` by `pages/roadmap/build.py`.

Run 3 recovered 115 of the 118 earlier westward tracks, passing the 95% test across all 18 detectors. Inspect the three misses, three shuffled passes and one close JPL position in the offline review. Establishing identities still needs follow-up.

## Where it stands

- **141** tracks passed the later-frame test across 18 Roman detectors
- **117** westward tracks, including two without a Run 2 counterpart
- **24** eastward tracks, including P1 and P2 from Run 2
- **97.46%** earlier westward tracks recovered. The three misses were #57, #99 and #109
- **3** shuffled passes, all near bright westward paths during confirmation
- **28.17** median westward 50% point in F146 AB, using 150 injections per detector
- **0.404** count slope (0.362–0.447), about 2.54 times as many per magnitude
- **1** track within 8″ of a JPL position. Its northward motion conflicts with the prediction

## On the branch

- **Run 3 on all 18 detectors**: per-frame templates, trailed filters, curved confirmation, shuffled controls, detector-specific photometry and 3,600 artificial movers
- **6 pages**: the field, guide, roadmap, Run 1 report, teaching sandbox and a new offline review of Run 3 and the JPL check
- **3 pre-registrations**: rules written before each run's data: PREREG.md, PREREG_run2.md, PREREG_run3.md
- **A notebook that says what failed**: NOTEBOOK.md logs every rung, the misses included
- **Two GPU comparisons**: Metal and CUDA each reproduced their own CPU map and the same 12 archived WFI07 candidate records exactly

## Fixed along the way

- **The search's brightness readout lost light.** Its median template kept part of each mover's own light, and its 4σ clip capped bright cores: 0.29 mag lost for most objects, up to 1.9 for the brightest. Re-measured with a template that leaves each object out; fake movers beside every object come back at 0.997.
- **The planted fakes were too broad.** Built from the average star shape and placed by linear interpolation, they read 0.64 mag faint where real objects read 0.29. The depth moved from 27.85 to 28.3 once that was accounted for.
- **One zero point for 18 detectors.** The frames' own keywords run 26.95–27.36 in F146. The sky, flat to 1% once each detector's own value is used, confirmed them.
- **A count slope that wasn't.** The first Run 2 fit mixed the search and injection magnitude scales. The correction moved the result from 0.76 to 0.36. Run 3 measures sensitivity separately on each detector.
- **P2's lost last stop.** A body 4 AU away bends off a straight line overnight. Stacking along curved tracks brought its last stop back at 50σ.

## Every road, nearest first

### This week, on the Mac (hours)

**Which tracks could have uncertain orbits?** · ready · Mac

WFI04 passed the position screen for 2021 HX17, but the directions differ. The slow westward prediction for 2020 KO54 also has a short observation arc.

- First step: Propagate the orbit covariance to Roman and compare the position and drift of each track.
- Done when: A ranked list of possible associations with uncertainties.

**Distances for the flagged nine** · complete · Cloud CPU

Eleven objects have no parallax distance: nine faint at one stop, one at a detector edge, one inconsistent. Two were tried here (109 became the Centaur candidate); the other nine need their detectors' frames again.

- Method: Re-fetched seven detectors' frames by range requests, cut 40 px boxes from the saved Run 2 decisions (pipeline/flagged_distances.sh), then curved-track scans with 60 sideways nulls.
- Result: One new distance: #75 on WFI10 at 27.4 AU (21.9–37.3). Its F158 stop sits 35 px from the detector edge, at 7.6σ. The other eight stay without one, each with its reason in results/run2/flagged/summary.json.

**Verify a second cutout copy** · ready · Any

All 121 archived cutouts were restored and the brightness measurements reproduced. The two planted lists are in results/run1/plants.

- First step: Use pipeline/verify_cutouts.py and compare its manifest with results/cutouts.json.
- Done when: The backup matches all 121 SHA-256 hashes.

### Run 3, on Metal and CUDA (complete)

**Measure the cost per detector** · complete · Mac and Colab

Metal and CUDA both reproduced their host CPU maps exactly. Transfers, templates and later-frame checks also contribute to the elapsed time.

- Method: Time the WFI07 gate and the WFI02 pilot. Overlap transfers on the remaining 16 detectors.
- Result: The 16 completed detector intervals totaled 8,741 seconds, excluding startup, calibration and interrupted work.

**Run 3 recovery test** · complete · Mac or CUDA

New templates can change which objects pass. The preregistered threshold was 95% of eligible earlier westward tracks.

- Method: Repeat both directions with real and shuffled exposure times and 200 artificial movers per detector.
- Result: All 18 reports passed validation. Recovery reached 97.46%. See the audit in results/run3/recovery.csv.

**Search at Hilda speeds** · complete · Mac or CUDA

The earlier search reached P2 near the velocity limit. A wider search probes faster eastward motion.

- Method: Search to 60 pixels per hour with trailed filters, then compare the later stack with 60 sideways trials.
- Result: The peak search recovered 882 of 900 eastward injections. Three distance scans hit the lower limit. Orbital classes remain open.

### Quests, the science (weeks)

**Neptune's Trojans?** · complete · Cloud CPU

As Roman saw it that night, Neptune's trailing Lagrange point L5 was 0.2° from the field centre, and 12 objects sit at 26–35 AU. Trojans share Neptune's 165-year orbit. One night can't tell them from other bodies at that distance; a second look months later can, because Trojans keep pace with Neptune.

- Method: Set a floor on each orbit's size from the one-night sideways speed, over every distance within 3σ, and propagated all allowed orbits to Roman's 2027 windows (pipeline/neptune_2027.py).
- Result: 8 of 13 ruled out at 3σ. The other 5 fit Neptune's orbit size only outside 1σ and only with e 0.33–0.97, unlike the known Trojans. No later Roman exposure covers them through 8 Dec 2026. 2027 search areas are in results/neptune_2027.json.

**Light curves** · complete · Cloud CPU

Every object has 120 frames spread over 13.8 hours. Splitting them into time bins could show the brightest ones flickering as they spin, and settle whether the odd F146 colours come from spin.

- Method: Binned each filter's frames in fours, fitted each bin at a fixed centre, and judged each object against 8 constant movers planted beside it (pipeline/lightcurve.py, rules fixed first).
- Result: 7 of 15 vary in both 4-hour blocks by 0.2–0.6 mag. Sine periods 6.1–10.8 h are exploratory (aliases, double peaks). The variable ones scatter twice as much in F146 colours, which suggests spin but does not settle it. See results/lightcurves.json.

**Moons** · idea · Mac

Many Kuiper belt objects come in pairs. At 44 AU a Roman pixel spans about 3,500 km, so a wide pair could show as a second, fainter source moving in step.

- First step: Stack each bright object along its own track, subtract its PSF, and look at what is left.
- Done when: Each of the brightest checked, with the separation and brightness a companion would need to be seen.

**Ice in the colours** · idea · Mac

F158 overlaps the strong 1.5 µm water-ice band; F106 sits where ice absorbs little. The first look gives F106 − F158 of −0.11 on average, about the Sun's. A cleaner test wants Roman's F129 and F184 too.

- First step: Fake-mover checks in F106 and F158, then compare bodies by distance and orbit class.
- Done when: Colours with errors that include calibration, and a short list of odd ones.

**The inner zoo** · needs data · Any

The curved search gives candidate distances. One night of motion is insufficient to assign a dynamical class.

- First step: Look for repeat visits and compare predicted motion across nights.
- Done when: Orbit classes with honest odds.

**Where the sizes break** · idea · Any

The full-field Run 3 fit gives a slope of 0.404. A single slope cannot locate a break.

- First step: Compare a broken power law with the single-slope fit while propagating uncertainty in the injection curves.
- Done when: A slope on each side of a break, or a limit on where it can be.

**The main-belt census** · idea · CUDA box

Main-belt asteroids cross this field at 7–20″ an hour and smear 5–15 px in every frame. Runs 1 and 2 didn't look for them. Finding them takes about 100 times the paths and trailed filters: a GPU job.

- First step: Write its own pre-registration, then a trailed-path search on one detector.
- Done when: A count and size distribution of small asteroids at F146 28.

**The bulge movie** · idea · CUDA box

Roman imaged the same bulge fields, 4–6° below the ecliptic, again and again from Sep 15 to Oct 20, in several filters. Bodies crossing them could be followed from night to night: orbits from Roman data alone. The catch is the crowd of stars.

- First step: Pick one detector, difference its nights, and look for anything that moves between them.
- Done when: Linked detections across nights and a first orbit.

**Long shots** · long shot · Any

An interstellar visitor would move faster than escape speed at its distance. The parallax fit allows only bound orbits, so a fit pressed against that limit deserves a second look; object 100's curved-track fit was one, with a weak last stop. Anything drifting slower than 1 px an hour, beyond about 300 AU, is below the grid. And program 1086's Oct 9 tiling covers λ 307–311° in one pass.

- First step: Flag every fit at the bound-orbit limit in each run; sketch what a slow-mover search would need.
- Done when: A logged answer for each, even if it is 'nothing there'.

### A machine, Blink on its own (months)

**Blink watches the bucket** · idea · CUDA box

The public bucket keeps filling. A job that lists it, spots new exposures near the ecliptic, and runs the search and the pages would make every new night a new hunt.

- First step: A daily diff of the bucket listing against bucket/manifests.
- Done when: A new ecliptic night searched without anyone asking.

**Tell the Minor Planet Center** · idea · Any

One-night tracklets become orbits when someone else's observations link to them. Reporting ours in the MPC's ADES format puts them where astronomers look.

- First step: Check the MPC's rules for one-night tracklets from a space telescope; write an ADES exporter.
- Done when: Tracklets submitted and acknowledged.

**A vetting model, the ML Ratchet way** · idea · CUDA box

ML Ratchet's rule: train only on simulations in real noise and grade on real data that never chose anything. Millions of fakes in real Roman frames for training; run 2's vetted and confirmed set as the final exam.

- First step: Follow docs/agent-brief.md to start models/blink-vet with its first rung.
- Done when: A model that beats the hand-written vetting on the exam, or a logged reason it can't.

**Others' telescopes** · long shot · Any

The brightest of ours are near F146 24. Rubin's deep stacks or a large ground telescope could follow them; one day a JWST proposal could take spectra of the best.

- First step: List the objects bright enough for each facility, with sky positions through 2027.
- Done when: A follow-up list someone could act on.

**A catalogue anyone can use** · idea · Any

Everything here came from public data; the catalogue should go back out the same way, with a page and a way to reproduce every number.

- First step: Freeze a version of the catalogue with its column notes and a citation.
- Done when: A tagged release people can download.

## Rules that come along

1. Rules before data: every run is pre-registered.
2. Fakes measure everything: depth, distances, brightness.
3. A control that can't contain real objects counts the false alarms.
4. Log every rung, and say what failed.

## Pages

- Run 3 field review: https://claude.ai/artifact/2SMnmcgFzWZpWb3sFR7BbL (also opens from disk: pages/review/index.html)
- How Blink works: https://claude.ai/artifact/JfYHyTQACm2u4RDY2JuZqJ
- The whole field: https://claude.ai/artifact/UWMnZsDBUFRfvk2jNYSC3d
- Run 1 report: https://claude.ai/artifact/Sh422Rc9xgvGr6FpVdZR5c
- Teaching sandbox: https://claude.ai/artifact/ESpFEPFCMvTb9Qbw7E1df9
