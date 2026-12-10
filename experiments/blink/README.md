# Blink: moving objects in Roman's public data

Shift-and-stack search for faint, slow-moving bodies (Kuiper Belt objects and beyond) in the Roman Space
Telescope's public calibrated frames. The search is classical: nothing here is trained yet. Write-up:
[`docs/experiments/blink.md`](../../docs/experiments/blink.md). Rules fixed before searching:
[`PREREG.md`](PREREG.md) (run 1) and [`PREREG_run2.md`](PREREG_run2.md) (run 2). Dated notebook:
[`NOTEBOOK.md`](NOTEBOOK.md). Results: [`RESULTS.md`](RESULTS.md), [`results.json`](results.json).

## Status, 2026-12-10

Run 2 is done: all 18 detectors of program 1083's night on the ecliptic (30 Sep – 1 Oct 2026).

- 118 moving objects confirmed: each found in 23 F146 frames and seen again where predicted in 96 later F106 and
  F158 frames, 3 to 13 hours on. About 430 per square degree to F146 ≈ 27.9.
- Distances from one night, by parallax: Roman's acceleration makes a distant object's drift speed up overnight by
  an amount that shrinks with distance. 107 measured; the middle half sit 34–53 AU from the Sun. For 78 the "8 AU"
  reading of the same drift is ruled out at 3σ or more. Checked by planting copies of every object at 8, 20 and
  45 AU: 259 of 318 come back inside their 1σ interval, median recovered/true 0.996–1.005.
- The field sits on Neptune's trailing Lagrange point: L5, as Roman saw it, falls on detector WFI12. 12 objects
  sit near Neptune's distance; one night cannot tell an L5 Trojan from a Plutino.
- The mirrored control (paths drifting east) turned up 2 real bodies drifting east, both on WFI02. P1 is 6.4 AU
  from the Sun by parallax, on an eccentric orbit.
- Not checked against known objects yet: JPL's service is unreachable from the cloud workspace.

## Pages

| Page | What it is | Live copy |
|---|---|---|
| `pages/field/index.html` | Whole field: detector map with every track, where the field points in the solar system, the parallax ruler and distances, brightness against completeness, a blinking gallery of all 118, the mirrored control, per-detector table, copyable catalogue. Needs its `field.json` and `img/` beside it (serve the folder: `python -m http.server`). | https://claude.ai/artifact/UWMnZsDBUFRfvk2jNYSC3d |
| `pages/sandbox.html` | Teaching sandbox: synthetic Roman and TESS frames, drag a path, sweep every path, read distance and size; map of the public bucket | https://claude.ai/artifact/ESpFEPFCMvTb9Qbw7E1df9 |
| `pages/run1_report.html` | Run 1 report: detector map, three-epoch blinks of each object, controls, completeness, table | https://claude.ai/artifact/Sh422Rc9xgvGr6FpVdZR5c |

`pages/*_src.html` are the sources of the two single-file pages; `python pages/build_pages.py [--report <assets.json>]`
injects their data. The field page's data and images come from `pipeline/field_summary.py`.

## Layout

| Path | What it holds |
|---|---|
| `bucket/` | List the public bucket and read every exposure's header with HTTP range requests. Outputs go to `work/bucket/`; committed copies are in `bucket/manifests/` (16,051 exposures in `exposures.csv.gz`). |
| `pipeline/` | Run 1 scripts (`fetch.sh`, `prep.py`, `drift.py`, `psf_width.py`, `search.py`, `vet.py`, `completeness.py`, `confirm_prep.py`, `confirm.py`, `sky_positions.py`, `fast_local.py`, `report_assets.py`) and run 2's: `rangeio.py` + `prep_remote.py` (range-read frame access), `run_detector.sh` / `run_field.sh` (one resumable chain per detector), `object_assets.py`, `cutouts.py`, `observer_state.py`, `astrometry.py` + `run_astrometry.sh` (parallax), `geometry.py`, `field_summary.py`, `known_objects.py` (JPL check, for a machine that can reach it). File lists in `pipeline/lists/`. |
| `results/run1/` | WFI07: candidate, vetted, confirmed and object lists, grid, completeness, frame metadata, stamp sheets, parallax. |
| `results/run2/wfiNN/` | The same for the other 17 detectors, plus mirrored-peak confirmations and parallax (`astrometry*.json`). |
| `results/` | `field_catalog.csv/.json` (all 118), `prograde_catalog.json`, `observer.json` (Roman's state per frame), `geometry.json`. |
| `work/` | Downloads, frame arrays and cutouts (about 17 GB left after run 2). Ignored by git, rebuilt by the steps below. |

## Rebuilding

Run everything from this folder. Needs numpy, scipy, pillow, astropy, asdf, `roman_datamodels`, `gwcs` and lz4.
The bucket is public over HTTPS (`https://stpubdata.s3.amazonaws.com/roman/public/...`), no AWS account.
`python -I` keeps the interpreter from importing anything sitting next to downloaded data.

Run 2 (about 6 minutes per detector on 2 cores and 7 GB of memory; frame arrays are deleted after each):

```bash
bash pipeline/run_field.sh                         # all 18, resumable; log in work/run2_field.log
python -I pipeline/observer_state.py work/prep/f146_wfi01/wcs work/prep/confirm_wfi01/wcs results/observer.json
bash pipeline/run_astrometry.sh                    # parallax for every object, with planted copies at 8, 20, 45 AU
python -I pipeline/field_summary.py pages/field    # catalogue, page data and images
python -I pipeline/geometry.py pages/field/field.json results/geometry.json && python -I pipeline/field_summary.py pages/field
```

WFI07 is run 1's detector; its frames were kept, so its cutouts came from `work/prep/f146_wfi07` and
`work/prep/confirm_wfi07` with `pipeline/cutouts.py` directly. Run 1's own commands:

```bash
bash pipeline/fetch.sh pipeline/lists/f146_wfi07.list 1083 work/raw/f146_wfi07
bash pipeline/fetch.sh pipeline/lists/confirm_wfi07.list 1083 work/raw/confirm_wfi07
python -I pipeline/prep.py pipeline/lists/f146_wfi07.list work/raw/f146_wfi07 work/prep/f146_wfi07
python -I pipeline/drift.py work/raw/f146_wfi07/r0108301001001001001_0001_wfi07_f146_cal.asdf work/prep/f146_wfi07/meta.json
python -I pipeline/psf_width.py work/prep/f146_wfi07
python -I pipeline/search.py work/prep/f146_wfi07 work/run/main
python -I pipeline/search.py work/prep/f146_wfi07 work/run/mirror --mirror
python -I pipeline/search.py work/prep/f146_wfi07 work/run/inject1 --inject 150 --seed 1
python -I pipeline/search.py work/prep/f146_wfi07 work/run/inject2 --inject 150 --seed 2
python -I pipeline/vet.py work/prep/f146_wfi07 work/run/main --png results/run1/main_stamps.png
python -I pipeline/vet.py work/prep/f146_wfi07 work/run/mirror --png results/run1/mirror_stamps.png
python -I pipeline/completeness.py work/run/inject1 work/run/inject2
python -I pipeline/confirm_prep.py pipeline/lists/confirm_wfi07.list work/raw/confirm_wfi07 work/prep/confirm_wfi07 \
    work/raw/f146_wfi07/r0108301001001001001_0002_wfi07_f146_cal.asdf
python -I pipeline/confirm.py work/prep/f146_wfi07 work/run/main work/prep/confirm_wfi07 --nulls 150 --png results/run1/confirm_stamps.png
python -I pipeline/sky_positions.py work/prep/f146_wfi07 work/run/main work/raw/f146_wfi07/r0108301001001001001_0013_wfi07_f146_cal.asdf
python -I pipeline/report_assets.py work/prep/f146_wfi07 work/prep/confirm_wfi07 work/run/main work/run/main/report_assets.json
python pages/build_pages.py --report work/run/main/report_assets.json
```

## Next, on a machine with more room

- **Known objects.** `python pipeline/known_objects.py` asks JPL's SB Identification API which catalogued bodies were
  in the field as seen from Roman (heliocentric state from `results/observer.json`) and matches them to the
  catalogue. `--dry-run` prints the request; the reply is saved to `results/sb_ident_response.json`.
- **Faster eastward movers.** The mirrored grid stops at 16.5 px/hr; P2 sits past its edge. A grid out to about
  40 px/hr on WFI02 (and the rest) costs about 6 times the search time.
- **Curved tracks for near objects.** For bodies a few AU out the overnight speed-up is several pixels, enough to
  push the F158 stop outside a straight-line window (P2). Stacking along the parallax model at a grid of distances
  would recover those stops and give their distances.
- **A vetting model.** Injected movers are labelled examples that never touch a real label; the 118 confirmed
  objects and the control peaks are the exam. The JWST team behind the deepest TNO survey so far used a network
  for the same job.
- **Colours.** Every object has F146, F106 and F158 stacks already; calibrated near-infrared colours need each
  filter's photometric zero point from the cal headers and an aperture correction from the reference stars.
- **Other nights.** No other Roman visit to this spot is in the bucket as of Dec 8, so orbits wait. Program 1054's
  bulge fields are next.

## Where ML Ratchet comes in

Vetting is the natural model. Synthetic movers built from the measured PSF and injected into real frames are
labelled examples that never touch a real label; confirmed objects and the control peaks make a real exam. Repo
rules apply: no real labelled training example, never commit downloads, plain writing.

## Help wanted

- `ssd-api.jpl.nasa.gov` (JPL small-body identification) is not reachable from the cloud workspace, so the
  known-object check has to run somewhere that can reach it: `pipeline/known_objects.py` is ready for that.
