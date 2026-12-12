# Pre-registration: run 3, a search that keeps its light

Written 2026-12-12 22:15 UTC, before any run-3 code or search output exists. Runs 1 and 2's rules (PREREG.md,
PREREG_run2.md) carry over except for the points below. Later changes go in NOTEBOOK.md with a date and a reason;
this file is not edited.

## Why a run 3

Run 2's checks found three ways the search and its tests lose or misread light (NOTEBOOK.md, 2026-12-10):

- The template, one median of all 23 frames, keeps part of each mover's own light: 18% for the median object.
- The planted movers were broader than real objects (the average star shape placed by linear interpolation), so the
  depth they measured was 0.35 mag too shallow for real objects, and it was measured on one detector.
- One zero point, 26.977, was used on all 18 detectors; their own run 26.95–27.36 in F146.

Run 3 fixes these and widens the eastward search to Hilda speeds. Expected: 0.1–0.2 mag more depth for bodies
drifting faster than about 4 px/hr, a depth measured on every detector, and the Hildas in the field.

## Data

- Unchanged: program 1083's ecliptic night, 24 F146 frames then 48 F106 and 48 F158, all 18 detectors, the same DQ
  bits and the same frame-drop rule (WCS offset more than 0.15 px from the night's median).

## Changes

1. **Template per frame.** For frame i, the per-pixel median of the search frames taken at least 40 minutes before
   or after it (8 to 15 frames on this sequence); if fewer than 8 qualify, the 8 farthest in time. Noise per pixel
   is inflated by 1 + π/(2 N_i) with that frame's own N_i, and the ±4σ clip uses it. A body drifting 4 px/hr has
   moved 2.7 px in 40 minutes; slower bodies still lose some light to the template, so completeness is reported
   against speed.
2. **Plants that look like real objects.** On each detector, an effective PSF built from its own stars at 4×
   sub-pixel sampling. A plant is that PSF sampled at its true sub-pixel position in each frame, summed along its
   294 s trail. Per detector: 150 plants on the retrograde grid's paths (25–150 AU drift, ±15°), F146 AB 26.5–29.0;
   50 on the eastward grid (20–60 px/hr), AB 24–28. One planted run per detector, same code as the search.
3. **Zero points** from each detector's own keywords (results/zeropoints.json). Magnitudes are reported as total AB
   magnitudes from `pipeline/photometry_check.py`'s method (template leaves the object out, 3 px aperture, star
   aperture correction); the search's own flux is not used for magnitudes.
4. **Eastward grid to 60 px/hr** (0.11″–6.5″/hr, within 25° of prograde along the ecliptic): circular orbits from
   about 3.4 AU outward, which covers the Hildas. Paths faster than 12 px/hr, which trail by a pixel or more in one
   exposure, use the PSF convolved with that trail as the per-frame filter.
5. **Curved-track confirmation** for eastward candidates: for each trial distance (2–60 AU) the parallax model
   predicts the later frames' track, as in `pipeline/curve_scan.py`. Confirmed if the best distance gives ν ≥ 5.0 in
   the combined F106 and F158 stack and beats the 99th percentile of 60 sideways tracks.
6. **False-alarm control.** The eastward grid now hunts real bodies, so it cannot be the null. Instead, both grids
   are rerun on every detector with the frame times shuffled (one fixed permutation per detector, seed 1083): no
   real mover stacks up under shuffled times, the noise does as before. Its peaks, vetted and confirmed counts are
   the false-alarm estimate.

## Unchanged

- Retrograde grid (0.8 px/hr step, 1.0–16.5 px/hr, within 25° of retrograde), matched filter σ 0.70 px for
  untrailed paths, noise rescaling, candidate threshold 6.5σ, vetting (each half ν ≥ 2.5, dropping the strongest
  frame leaves ν ≥ 6.0, template under 30σ), and straight-line confirmation for retrograde candidates (ν ≥ 5.0
  within ±3 px and ±0.6 px/hr, 150 null windows).

## Gate before any new search

- New code (a GPU shift-and-stack, say) is first run with run 2's settings on WFI07: its ν map must match the CPU
  code to RMS ≤ 0.05σ, and it must return run 2's candidate list exactly. Nothing new is searched until it does.

## Outcomes reported

- Per detector: peaks, vetted, confirmed; 50% completeness in AB from its own plants, against speed; the
  shuffled-time false alarms.
- Of run 2's 118 (less those that left the detector), how many run 3 finds again. Fewer than 95% means the new
  template lost real objects, and that is reported as a failure, with the misses listed.
- New confirmed objects, each through the same tests. Eastward bodies with curved-track distances.
- The count slope again, with each detector's measured completeness.

## Not decided here

Main-belt speeds (above 60 px/hr), drifts slower than 1 px/hr, orbits, links to other nights or programs, reports
to the Minor Planet Center, light curves and companions. Each gets its own rules before it gets data.
