# Blink: where it stands, where it could go

As of 2026-12-12. Generated from `pages/roadmap/roadmap.json` by `pages/roadmap/build.py`; as a page with a star chart: https://claude.ai/artifact/DzjkdeVvQ248Aj8DaUxAZi.

One public night from the Roman Space Telescope gave us 118 faint bodies moving through the outer solar system, two coming the other way, and one that may be a Centaur. That's the start. This page says what exists on the branch today, what broke and got fixed along the way, and every road we can see from here, from a few commands on the Mac to a machine that watches the sky for us.

## Where it stands

- **118** moving bodies confirmed in one night, on all 18 detectors (0.28 square degrees)
- **107** distances from parallax; middle half 34–53 AU, median 41.7
- **2** bodies drifting the other way: P1 at 5.8 AU on an eccentric orbit, P2 at 4.1 AU, probably a Hilda
- **1** Centaur candidate, object 109: about 17 AU, tilted at least 17° (weak)
- **12** bodies at 26–35 AU in a field 0.2° from Neptune's L5 point
- **28.3** F146 AB magnitude where the search finds half of everything
- **0.36** count slope (0.32–0.40), close to JWST's 0.29
- **0** checked against known catalogues so far

## On the branch

- **29 pipeline scripts**: range reads from the public bucket, search, vetting, confirmation, parallax, curved tracks, photometry, zero points, colours, count slope, pages
- **5 pages**: the field, the guide, this roadmap, the run 1 report and the teaching sandbox; every one has its source on the branch
- **3 pre-registrations**: rules written before each run's data: PREREG.md, PREREG_run2.md, PREREG_run3.md
- **A notebook that says what failed**: NOTEBOOK.md logs every rung, the misses included

## Fixed along the way

- **The search's brightness readout lost light.** Its median template kept part of each mover's own light, and its 4σ clip capped bright cores: 0.29 mag lost for most objects, up to 1.9 for the brightest. Re-measured with a template that leaves each object out; fake movers beside every object come back at 0.997.
- **The planted fakes were too broad.** Built from the average star shape and placed by linear interpolation, they read 0.64 mag faint where real objects read 0.29. The depth moved from 27.85 to 28.3 once that was accounted for.
- **One zero point for 18 detectors.** The frames' own keywords run 26.95–27.36 in F146. The sky, flat to 1% once each detector's own value is used, confirmed them.
- **A count slope that wasn't.** The first fit said 0.76, far steeper than JWST. It mixed the search's magnitudes with the fakes' scale. Fixed, it is 0.36.
- **P2's lost last stop.** A body 4 AU away bends off a straight line overnight. Stacking along curved tracks brought its last stop back at 50σ.

## Every road, nearest first

### This week, on the Mac (hours)

**Which ones are new?** · ready · Mac

Nothing has been checked against the catalogues yet: JPL's lookup service is blocked from the cloud workspace. The brightest few could be known from deep ground surveys; most are fainter than those reach.

- First step: python pipeline/known_objects.py (one query to JPL's SB Identification service from Roman's own position; writes results/known_objects.json)
- Done when: Each object marked known, with its designation, or not known.

**Distances for the flagged nine** · ready · Mac

Eleven objects have no parallax distance: nine faint at one stop, one at a detector edge, one inconsistent. Two were tried here (109 became the Centaur candidate); the other nine need their detectors' frames again.

- First step: Download the frames for WFI01, 03, 06, 10, 12, 13 and 16, cut wider boxes with pipeline/cutouts.py --pad 40, then run pipeline/curve_scan.py on each.
- Done when: Each has a distance or a stated reason it can't have one.

**Keep the working data** · ready · Any

The code and results live on the branch. The cutouts (659 MB) and the planted runs live only in the cloud workspace, which expires. Without them, every photometry rerun means downloading frames again.

- First step: Copy work/cutouts and work/run to the Mac or the CUDA box.
- Done when: A second copy exists off the cloud.

### Run 3, on the CUDA box (days)

**A search on the GPU** · next · CUDA box

Every path's sum is independent, which is what a GPU does thousands of at once. The RTX 3080 should turn 6 minutes per detector into well under one.

- First step: Port search.py's shift-and-stack to CuPy or PyTorch; pass the gate in PREREG_run3: WFI07's significance map within 0.05σ of run 2 and the same candidates.
- Done when: The gate passes.

**Run 3: keep the light** · next · CUDA box

A template made from frames 40 minutes away no longer eats a mover's light; fakes built from each detector's own sharp PSF measure the depth truly, on all 18.

- First step: Follow PREREG_run3.md as written.
- Done when: Depth measured on every detector; run 2's objects found again (95% or better), new ones confirmed.

**The Hildas** · next · CUDA box

P2 was found at the very edge of the eastward grid. Hildas, the asteroids that ride in a 3:2 dance with Jupiter, cross this field at 2–6″ an hour, faster than anything run 2 searched eastward.

- First step: Part of run 3: the eastward grid to 60 px/hr with trailed filters and curved-track confirmation.
- Done when: Every Hilda in the field down to the depth, with distances.

### Quests, the science (weeks)

**Neptune's Trojans?** · needs data · Any

As Roman saw it that night, Neptune's trailing Lagrange point L5 was 0.2° from the field centre, and 12 objects sit at 26–35 AU. Trojans share Neptune's 165-year orbit. One night can't tell them from other bodies at that distance; a second look months later can, because Trojans keep pace with Neptune.

- First step: Predict where each of the 12 would be in 2027 if it is a Trojan and if it isn't, and look for any Roman, JWST or ground data near those spots.
- Done when: Each of the 12 is called a Trojan, ruled out, or waiting on named data.

**Light curves** · ready · Mac

Every object has 120 frames spread over 13.8 hours. Splitting them into time bins could show the brightest ones flickering as they spin, and settle whether the odd F146 colours come from spin.

- First step: Time-binned masked stacks for the 13 brighter than F146 26 (pipeline/colors.py already stacks each filter).
- Done when: A brightness-against-time curve for each, with periods where the data allow.

**Moons** · idea · Mac

Many Kuiper belt objects come in pairs. At 44 AU a Roman pixel spans about 3,500 km, so a wide pair could show as a second, fainter source moving in step.

- First step: Stack each bright object along its own track, subtract its PSF, and look at what is left.
- Done when: Each of the brightest checked, with the separation and brightness a companion would need to be seen.

**Ice in the colours** · idea · Mac

F158 overlaps the strong 1.5 µm water-ice band; F106 sits where ice absorbs little. The first look gives F106 − F158 of −0.11 on average, about the Sun's. A cleaner test wants Roman's F129 and F184 too.

- First step: Fake-mover checks in F106 and F158, then compare bodies by distance and orbit class.
- Done when: Colours with errors that include calibration, and a short list of odd ones.

**The inner zoo** · needs data · Any

A comet-like body at 5.8 AU, a probable Hilda at 4.1 AU and a tilted Centaur candidate at 17 AU, all in one night. Each wants an orbit, and an orbit wants more nights.

- First step: Curved-track distances for every eastward find in run 3; watch the bucket for revisits of this patch.
- Done when: Orbit classes with honest odds.

**Where the sizes break** · idea · Any

Counts climb by 10^0.36 per magnitude here and 10^0.29 in JWST's fainter search. Somewhere around this depth the climb is known to slow; with run 3's depth and per-detector completeness, this field can say where.

- First step: Rerun pipeline/count_slope.py on run 3's catalogue and completeness.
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

- How Blink works: https://claude.ai/artifact/JfYHyTQACm2u4RDY2JuZqJ
- The whole field: https://claude.ai/artifact/UWMnZsDBUFRfvk2jNYSC3d
- Run 1 report: https://claude.ai/artifact/Sh422Rc9xgvGr6FpVdZR5c
- Teaching sandbox: https://claude.ai/artifact/ESpFEPFCMvTb9Qbw7E1df9
