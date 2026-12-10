# Pre-registration: first real run

Written 2026-12-10 02:10 UTC, before any search output on real frames existed. Changes after this point go in
LOG.md with a date and a reason; this file is not edited.

## Data

- Roman WFI, program 1083, the on-ecliptic field (RA 303.12°, Dec −19.93°, ecliptic latitude −0.2°), 2026-09-30.
- Detector WFI07 only. F146 exposures 2 to 24 (23 frames of 294 s, 5.2 min apart, about 1.9 h).
  Exposure 1 is left out: its WCS puts it 0.28 px off the other 23, which agree to 0.03 px.
- Pixels with these DQ bits are dropped: DO_NOT_USE, SATURATED, JUMP_DET, GW_AFFECTED_DATA, HOT, WARM, DEAD,
  TELEGRAPH, OTHER_BAD_PIXEL, NO_LIN_CORR, NO_GAIN_VALUE, UNRELIABLE_FLAT, NON_SCIENCE, REFERENCE_PIXEL.

## Search

- Template: per-pixel median of the 23 frames. Difference = frame − template. Noise per pixel from the `err`
  array, inflated by 1 + π/(2·23) for the template.
- Per-frame difference values are clipped at ±4σ before stacking (unflagged cosmic rays). Template pixels more
  than 300σ above sky are masked, grown by 3 px.
- Matched filter: Gaussian, σ = 0.70 px (98.9% of the efficiency of the measured pixel-averaged PSF).
- Paths: straight lines, integer-pixel shifts, time measured from mid-sequence. Velocity grid step 0.8 px/hr.
  Directions within 25° of retrograde along the ecliptic. Speeds 1.0 to 16.5 px/hr
  (about 0.11″ to 1.8″ per hour: from beyond 300 AU in to about 15 AU at this geometry).
- Significance ν = Σψ / √Σφ, rescaled by its robust spread measured on single-velocity stacks.

## What counts

1. Candidate: a local maximum with rescaled ν ≥ 6.5, more than 8 px from the detector edge.
2. Survives vetting if all hold:
   - each half of the sequence (frames 2–12, 13–24) gives ν ≥ 2.5 at the candidate's path;
   - dropping the single strongest frame leaves ν ≥ 6.0;
   - the template at the start position is less than 30σ above sky (not a star residual).
3. Confirmed if the predicted track into the 96 later frames (48 F106, then 48 F158, up to 12 h later) gives
   ν ≥ 5.0 in their combined stack, within ±3 px of the prediction and ±0.6 px/hr of the F146 velocity.

## Controls

- False alarms: the identical search on the mirrored (prograde) half of the bowtie, where no bound object beyond
  15 AU can appear at this elongation (114.5°). Its candidate and vetting counts estimate the false-alarm rate.
- Completeness: synthetic movers built from the measured PSF, injected into the difference frames at known
  magnitudes (F146 AB 26.0 to 28.6) and paths, recovered with the same code. Reported as the 50% completeness magnitude.
- Zero point: 26.98 AB for 1 DN/s, from the frame's own photometry keywords.

## Not decided here

Orbit fitting, links to other detectors or nights, and any claim beyond "a moving source, confirmed in
independent frames" wait until something passes step 3.
