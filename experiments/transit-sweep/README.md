# Transit sweep: find dips blind, then let TransitNet vet them

**Status (10 Dec 2026): scripts, a three-star smoke test and three runs on TransitNet's 40 dev stars. No sector has been swept. There is no candidate list.**

TransitNet is a vetter. It reads a dip that someone else has found: it needs a period, an epoch and a duration, and
its exam took those from catalogues. Its card lists a "find it" step as future work. This folder is that step, built
outside the model: a box search (`bls.py`) finds the strongest periodic dip in each star's light curve, and the
released TransitNet, unchanged, says what the dip is.

The search is the expensive part. One sector of one star is about 10,000 trial periods times 18,000 points. In numpy
that took about 5 s per sector on the build machine, so a whole sector of about 20,000 stars is more than a day on
one core. `bls.py` runs the same code on a CUDA GPU through torch (`--device cuda`).

**GPU speed, measured 10 Dec 2026** on an RTX 3080 (10 GB, Windows, torch 2.11 + CUDA 12.8), one sector each of six
dev stars (13,656 to 18,039 points, 9,247 to 11,104 trial periods):

- box search: 0.10 to 0.13 s on the GPU against 3.8 to 5.6 s in numpy, a median speed-up of 43×; SNR agrees to
  2 × 10⁻¹⁴;
- a whole star-sector (flatten, search and TransitNet's vetting): median 0.17 s + 0.03 s, after a one-off CUDA start-up
  of about 2.5 s.

At that rate a sector of about 20,000 stars is about 70 minutes of compute on this card, against more than a day in
numpy. Downloading the light curves (about 5 GB a sector) was not timed.

## What a sweep is for, and what it is not

- **It is** a harder test of TransitNet than its exam: no catalogue ephemeris, the period comes from a blind search.
  The useful numbers are how many catalogued planets and TOIs come back as candidates, how many simulated planets do
  (`--inject`), and how many "candidates" appear when the flux is turned upside down and no real dip can exist
  (`--invert`).
- **It is not** a search of unexamined data. NASA's SPOC pipeline has already searched every 2-minute light curve.
  A signal here that is not a TOI was most likely seen and rejected by SPOC, or is an eclipsing binary, a variable
  star or an instrument artefact. This folder does not cross-match SPOC's threshold-crossing events or the TESS
  eclipsing-binary catalogue; until it does, "not catalogued" means only "not in the TOI list or the confirmed-planet
  table".
- **A candidate is not a planet.** On its exam TransitNet also called 66 % of follow-up false positives planets
  (AUC 0.835). Photometry alone cannot rule most of them out.
- **Nothing here feeds back into the model.** No sweep result may choose a rung, a threshold in the model or a prior.

## The rule, fixed before any sweep

Written on 7 Dec 2026 in `sweep.py`, tuned on nothing:

1. Each sector of a star is flattened (TransitNet's running median, 1.5-day window, no transit mask) and searched
   alone, for periods from 0.5 days to half the sector's span. The star's strongest box goes forward.
2. It is vetted if the box search scores it at SNR 7 or more. TransitNet then reads all the star's sectors.
3. It is a **candidate** if TransitNet's own box SNR is at least 9, it saw at least 3 transits, and
   `p_planet` is at least 0.5.

If the rule needs changing (see the smoke test below), change it on dev stars or on injections, date the change here,
and keep the old rule's numbers.

## Smoke test (the only thing run so far)

The three real stars bundled in `models/transitnet/examples/`, searched blind (`tests/test_transit_sweep.py` repeats
the TOI-270 c and TOI-617.01 rows on single sectors):

| Star | Catalogue period | Found | TransitNet `p_planet` | Candidate? |
|---|---|---|---|---|
| TOI-270 c (planet) | 5.6605 d | 5.6607 d | 1.00 | yes |
| pi Men c (planet) | 6.2678 d | 6.2652 d | 0.90 | yes |
| TOI-617.01 (false positive) | 2.4223 d | 2.4226 d | 0.14 | no |

- **Inverted control: 1 of 3 passed the rule.** TOI-617's inverted light curve gave an 11.3-day, 4-transit signal that
  TransitNet called a planet at 0.79. Three stars are not a rate, but it says the rule as written lets false alarms
  through. The box search's own detection efficiency for that signal was low (3.8, against 13 to 17 for the three
  real dips); a cut on it is the obvious next rule, to be set on dev stars, not on these.
- **Injection: 2 of 3 simulated planets came back as candidates.** The third was injected into TOI-617, where the
  star's own, deeper false-positive signal won the search.
- These three stars are exam examples. They were used here only to see that the code runs. Nothing was tuned on them.

## 10 Dec 2026: a detection-efficiency cut, tried on dev stars and not adopted

The smoke test suggested a cut on the box search's detection efficiency (SDE). It was tried on TransitNet's 40 dev
stars (20 planets, 20 follow-up false positives; TransitNet's own split, so no exam star). The rule for setting it was
committed before the runs (`8d41326`, `SDE_GRID` and `MAX_LOST` in `sweep.py`): the smallest SDE on a 0.5 grid at which
no inverted dev star passes, adopted only if it loses at most 2 of the dev planets the old rule recovers.
`python sweep.py calib --run dev --control dev_inv --inject-run dev_inj` writes `calibration.json`.

| Dev run (40 stars each) | Old rule | With SDE ≥ 20.0 |
|---|---|---|
| Planets recovered at the catalogue period | 14 of 20 | 0 of 20 |
| False positives called candidates | 13 of 20 | 1 of 20 |
| Inverted stars called candidates | 4 of 40 | 0 of 40 |
| Injected planets recovered | 22 of 40 | 4 of 40 |

**The cut fails its own test, so the rule is unchanged.** Three of the four inverted stars that pass have SDE 3.6, 6.0
and 6.7, below every recovered dev planet (8.9 to 19.9). The fourth, TOI-4394.01 turned upside down, has SDE 19.9: a
strong 3.13-day signal from the star's own variability, which inversion does not remove. No SDE value separates it.

What the dev runs show about the rule as it stands:

- **False alarms on inverted data: 4 of 40 (10 %).** TransitNet also called 13 of 20 dev false positives candidates,
  so a candidate from this rule is weak evidence on its own.
- **Recall: 14 of 20 dev planets; 22 of 40 injected planets** (period 1 to 12 d, radius ratio 0.02 to 0.12).
- A lower cut (SDE ≥ 7) would drop three of the four inverted stars and none of the 14 planets. It is not adopted:
  that value was read off these runs, not set by the rule written before them. It is a hypothesis to test on a fresh
  set of stars.

## Limits

- One signal per star: the strongest. A second planet, or a planet on a star with a deeper eclipse, is not found.
- Sectors are searched one at a time, so periods longer than about 13 days are out of reach, and a dip too shallow for
  one sector is missed even if several sectors together would show it.
- The pre-search flattening has no transit mask. Dips longer than about half a day are partly flattened away.
- The inverted control is not exact. Upside down, flares become dips, so it can over-count.
- `--inject` draws period 1 to 12 d and radius ratio 0.02 to 0.12, log-uniform, with circular orbits and fixed limb
  darkening. It measures completeness for that population only.

## To run

```bash
export ML_RATCHET_WORK=/path/with/space              # light curves: about 0.25 MB per star-sector
pip install astropy                                  # the downloader reads FITS
python models/transitnet/training/fetch_catalogs.py  # TOI list and confirmed planets, for the cross-match
cd experiments/transit-sweep
python sweep.py jobs --sector 70 --limit 500         # start small; drop --limit for the whole sector
python ../../models/transitnet/training/fetch.py $ML_RATCHET_WORK/transit-sweep/jobs_s70.json 16
python sweep.py search --run s70 --sector 70 --device cuda
python sweep.py search --run s70_inv --sector 70 --device cuda --invert
python sweep.py search --run s70_inj --sector 70 --device cuda --inject
python sweep.py rank --run s70 --control s70_inv     # candidates.csv, summary.json
python sweep.py rank --run s70_inj                   # how many injected planets came back
```

`search` is resumable: it appends one line per star to `rows.jsonl` and skips stars already there.
`sweep_colab.ipynb` is the same sequence for a Google Colab GPU, with the work folder on Drive.

## Files

| File | What it does |
|---|---|
| `bls.py` | The box search, batched over periods, on numpy or torch. |
| `sweep.py` | `jobs` (list a sector's light curves), `search` (find and vet, with the two controls), `rank` (apply the rule, cross-match, summarise). |
| `sweep_colab.ipynb` | The run on Colab. |

Data: TESS SPOC light curves from MAST (public; cite TESS and MAST), the ExoFOP TOI list and the NASA Exoplanet
Archive, as for TransitNet (`DATA_LICENSES.md`). Nothing downloaded is committed.
