# Pre-registration: run 2, the rest of the field

Written 2026-12-10 03:05 UTC, before any detector other than WFI07 was searched. Run 1's rules (PREREG.md) carry
over unchanged except for the points below. Later changes go in NOTEBOOK.md with a date and a reason.

## Data

- The same night and exposures as run 1 (program 1083, ecliptic field, 24 F146 frames then 48 F106 and 48 F158),
  on the other 17 detectors: WFI01–WFI06 and WFI08–WFI18.
- Arrays come from range reads of the `data`, `dq` and `err` blocks (`pipeline/rangeio.py`), checked byte-identical
  to the full-file reader on WFI07. WCS, times and ephemeris come from each exposure's `_wcs.asdf`, whose level-2
  WCS matches the cal file's exactly.

## One rule made general

- Run 1 dropped exposure 1 by hand for a 0.28 px registration offset. From now on: a search frame whose WCS offset
  from the night's median offset exceeds 0.15 px is dropped. On WFI07 this drops exactly exposure 1.

## Unchanged

- Template, clipping, bright-star mask, matched filter (σ 0.70 px), velocity grid (0.8 px/hr step, within 25° of
  retrograde along the ecliptic, 1.0–16.5 px/hr), noise rescaling, candidate threshold 6.5σ, vetting tests, and the
  confirmation test (ν ≥ 5.0 in the later frames within ±3 px and ±0.6 px/hr), with 150 null windows per object.
- The ecliptic direction and expected drift are recomputed per detector from its own WCS.

## Controls

- The mirrored search runs on every detector. Its peaks over 6.5σ are counted and each is checked against the
  detector's real movers, as in run 1.
- Completeness is not re-measured per detector: same exposures, PSF and depth. A detector whose significance scale
  differs from WFI07's (0.962) by more than 5% is flagged.

## Outcomes reported

- Per detector: peaks, vetted, confirmed, mirrored peaks, significance scale.
- A track that leaves the detector before the later frames is reported as "left the detector", not as a failure.
- Field total, sky positions, drift-implied distances, and the distance distribution of confirmed objects.
