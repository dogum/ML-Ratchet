> **Lab notebook.** The build notes as recorded during the original build in a cloud project (Oct–Nov 2026), kept
> as written. Paths like `/home/claude/...` and `/mnt/user-data/outputs` refer to that build machine: in this repository
> the code is in `training/` and everything it writes goes to `work/` (see `training/_paths.py`). Page links to
> claude.ai are the original private copies; the lab now lives at `lab/index.html`.

# TransitNet — status (3 Nov 2026, v1.0)

- **What it is:** a network that decides whether a periodic dip in a TESS light curve is a planet, and if so measures it. It was trained on zero real planets. Fourth project in the physics-ML collection, after ChirpNet, SunDoctor and CellSense.
- **Page:** https://claude.ai/artifact/1hdMeCpp4qDXBN3a8B9Ff5
  - Hero: TOI-270 c.
  - Real-star explorer with 10 picks: HD 209458 b, KELT-9 b, pi Men c, LHS 3844 b, HD 219134 b, TOI-700 b, and the false positives TOI-617.01, TOI-236.01, TOI-570.01, TOI-523.01.
  - "Make a dip" lab: four real pool stars; inject a planet, a binary or a background binary. The transit model, folding and network all run in JS; parity with Python is about 1e-7.
  - Exam, ratchet, how it works, use it, limits.
- **Release:** `transitnet-v1.0.zip` (2.9 MB), containing:
  - `transitnet.py` (numpy; `TransitNet().read(...)` and `load_spoc`)
  - `pipeline.py`
  - weights
  - `demo.py` with 3 real stars
  - `MODEL_CARD.md`, `README.md`
  - `training/`
- The cloud workspace (`/home/claude/transit`) is ephemeral. The zip and the page are the durable copies.

## Data (all reachable from the sandbox)

- NASA Exoplanet Archive pscomppars, via the TAP API.
- ExoFOP TOI list (CSV).
- MAST: astroquery for product lists; downloads redirect to the stpubdata S3 bucket.
- 7,778 SPOC 2-minute light curves, about 2 GB, compacted to npz.
- Not reachable: VizieR/CDS (connection reset), so the Claret limb-darkening tables could not be used.
- Real set:
  - 1,625 confirmed planets with P ≤ 25 d, Tmag ≤ 13.5 and a detectable depth, up to 3 sectors each
  - 992 TOIs that follow-up marked false positive (FP), up to 2 sectors each
  - 77 TOIs marked false alarm (FA)
- Dev set: 20 planets and 20 FPs (seed 2026). Their whole host stars are excluded from the exam.
- Noise pool: 2,200 ordinary 2-minute targets, 220 from each of 10 sectors spread across the mission.

## Physics and pipeline

- Exact quadratic limb-darkened occultation (Gauss-Legendre, any p). Matches batman to ≤ 0.94 ppm.
- Eclipsing binaries, background binaries (third light 3–3,000×), Keplerian eccentric orbits, centroid-shift physics.
- Pipeline:
  - running-median detrend that masks the transit
  - per-sector transit-time search, then a linear ephemeris through it (catalogue periods drift; e.g. TOI-270 d's composite period is off by 0.0025 d)
  - fine refit
  - views: local 201, secondary 101, global 401, odd/even 101, centroid 101
  - sibling planets and TOIs cut out
- Limb-darkening prior recalibrated on free fits to the dev planets: median u1+u2 is 0.54, so q1 was changed to 0.15–0.55.

## Ratchet

- **Objective:** 0.5 × (2·AUC − 1) + 0.5 × mean parameter skill, on a frozen 5,000-reading set (`val2`, v2 physics).
- **Dev gate:** log-loss may not be more than 0.05 worse, and the radius-ratio (k) error may not be more than 1 point worse.

| Rung | Change | Result |
|---|---|---|
| 1 | Baseline | Kept |
| 2 | LD prior from dev planets, plus centroids in the data | Rejected: the absolute-k head failed to learn (k error 34%) |
| 3 | Parameters as corrections to the model-free estimates (k from √depth, a/R* from P and T14), on the rung 2 data | **Kept, released** |
| 4 | Centroid branch | Rejected: +0.002 only, needed +0.01 |

## Exam (released rung 3)

Classification:

- 1,196 planets and 832 FPs with SNR ≥ 7.
- AUC 0.835.
- 98% of planets called planet, but 66% of FPs also called planet.
- Breakdown of FPs called planet:

| FP type | Called planet |
|---|---|
| Nearby EB / centroid offset (NEB) | 64% |
| Eclipsing or spectroscopic binary (EB/SB) | 62% |
| Other | 71% |

- Some real planets get scored low: TOI-2109 b at 0.00, TOI-1518 b at 0.30.
- TOI-617.01, a nearby-EB false positive, is called a background binary at 98%.

Parameters (median error) by SNR:

| SNR | Rp/R* | √depth baseline | b | a/R* | Rp/R* in 68% interval (pub. error added) |
|---|---|---|---|---|---|
| 100+ | 1.6% | 4.4% | 0.07 | 4.2% | — |
| 20–100 | 3.5% | 5.7% | — | — | — |
| 7–20 | 6.7% | 6.8% | — | — | — |
| All | — | — | — | — | 70% (b 79%, a/R* 71%) |

- Least-squares fit on the same folded data (0.8 s per star): Rp/R* 2.3% / 4.7% / 10.7% for SNR 100+ / 20–100 / 7–20. TransitNet beats it everywhere except a/R* at high SNR (3.7% vs 4.2%).

## Lessons

- Calibrating the simulator on dev units worked again: the limb-darkening prior came from free fits to the dev planets.
- Predicting corrections to model-free estimates beat predicting absolute values. It removed a 3–5% k bias seen even on simulated data.
- Catalogue ephemerides need per-sector alignment.
- Photometry alone cannot rule out most TOI false positives: they already passed SPOC vetting.

## Next ideas

- A physical planet-size cap, low-mass stellar companions and R* as an input, to target the SB1-type false positives.
- Difference-image centroids rather than MOM_CENTR.
- Claret LD tables if a mirror becomes reachable.
- Single transits.
- A "find it" step (in-browser BLS).

## Corrections

- 14 Nov 2026: Card: the two signal-to-noise tables count different things: 1,175 planets with a published Rp/R* in the first, all 1,196 confirmed planets per bin in the second. Both now say so. Rung 3 is marked released. Network and credits sections added. The Claret limb-darkening tables are now listed under help_wanted. No verdict changed.

## 15 Nov 2026: rebuild, rung 5 (least-squares polish) rejected, nothing released

Exam rows that were not wins: a/R* at SNR 100+ (4.2% vs the least-squares fit's 3.7%) and false positives also called
planet (66%).

- **Rebuild.** No work/ data was local. `fetch_catalogs.py` (new) downloads pscomppars (6,470 rows) and the ExoFOP TOI
  list (8,175 rows) as of 15 Nov 2026. The MAST portal query in `catalog.py` timed out on 400-star chunks, so the
  product lists now come from MAST's per-sector bulk download scripts (sectors 1–108; same SPOC 120-s products).
  `targets.py` uses the same lists for the noise pool. 7,964 light curves downloaded (none failed).
- **The split is not v1.0's.** The catalogues have changed since 3 Nov, so the rebuilt real set has 1,636 planets, 995
  FPs and 77 FAs (2,708 readings) and the seed-2026 draw picks different dev stars; TOI-1518 b, a v1.0 exam planet named
  in the limits, is now in dev. The v1.0 split was never written to the repository and cannot be recovered. Rebuilt
  exam: 1,612 planets, 975 FPs, 77 FAs. val2 rebuilt with seed 99 on the rebuilt pool: rung 3 scores 0.863 (0.859 on
  the original).
- **The a/R* loss does not show on simulation, and barely on dev.** On val2 at SNR 100+ the released network gets a/R*
  to 3.3% (median, 736 planets) and the least-squares fit to 3.8% (300 drawn at random): the network wins. On dev only 4
  planets have SNR 100+; the fit wins on 2 (TOI-1518 b 1.7% vs 13.7%, KELT-10 b 0.6% vs 2.4%) and the network on 2. At
  SNR 50+ (10 planets) the network wins, 2.6% vs 6.0%.
- **Rung 5, scored anyway because it was defined and committed before these checks** (`polish.py`): a least-squares
  transit fit with free limb darkening, started at the network's reading, combined with the network by covariance.
  val2 0.841 vs 0.863: rejected. Worse on every parameter skill (b 0.585 -> 0.495, log a/R* 0.915 -> 0.859); at SNR
  100+ a/R* 3.4% vs 3.3%. The fit's covariance ignores limb-darkening and red-noise systematics, so it is overconfident
  and pulls the network off. Dev a/R* got worse too (3.3% -> 8.0%).
- **False positives: dev shows it, nothing tried.** 12 of 20 dev FPs are called planet (60%), and the simulator already
  injects eclipsing binaries and diluted background binaries. A physical radius cap is the obvious next rung: with the
  TIC stellar radius, 3 of those 12 imply a radius over 24 Earth radii (TOI-1191.01 36, TOI-3078.01 29, TOI-4394.01 45),
  larger than any known planet, while every dev planet is under 20. val2 does not carry the stellar radius, so it would
  need its own rule; it was not tried.
- **Outcome:** v1.0 stays the release; no exam was run (no new version).

## 27 Nov 2026 — audit resolution

The two-reviewer audit (`docs/audits/`). The reader refuses constant flux (NaN probabilities) and warns when no point falls inside any transit core.

## 12 Dec 2026 — the split will be frozen at the next rebuild

The v1.0 split cannot be recovered: neither the lab page nor `training/ratchet.json` lists exam readings by star or
name. (QuakeNet's could be, from its lab page; see its notebook.) `split.py` now writes the split it draws, as
(kind, name) pairs plus the dev stars' TIC ids, to `work/data/split_v2.json`; that file is to be copied to
`training/split_v2.json` and committed, and later runs read it instead of drawing. Readings in neither list (other
readings on dev stars, or readings new to the catalogue) enter nothing. Checked on a made-up 95-reading set: the second
run reads the file and gives the same split. Nothing was rebuilt here: `real_meta.json` needs the ~8,000 light curves.
