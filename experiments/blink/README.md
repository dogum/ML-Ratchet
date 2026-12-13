# Blink: moving objects in Roman's public data

Shift-and-stack search for faint, slow-moving bodies (Kuiper Belt objects and beyond) in the Roman Space
Telescope's public calibrated frames. The search is classical: nothing here is trained yet. Write-up:
[`docs/experiments/blink.md`](../../docs/experiments/blink.md). Rules fixed before searching:
[`PREREG.md`](PREREG.md) (run 1), [`PREREG_run2.md`](PREREG_run2.md) (run 2) and [`PREREG_run3.md`](PREREG_run3.md) (run 3). Dated notebook:
[`NOTEBOOK.md`](NOTEBOOK.md). Results: [`RESULTS.md`](RESULTS.md), [`results.json`](results.json).

## Run 3 · 13 December 2026 UTC

**The full field passed the recovery test.** The [preregistered search](PREREG_run3.md)
recovered 115 of 118 earlier westward tracks (97.46%, target 95%). It confirmed 117 westward
and 24 eastward tracks across all 18 detectors. Of those, 24 have no Run 2 counterpart.
Three westward control tracks also passed with shuffled timestamps. All three came within
one pixel of bright real tracks during confirmation. The sample needs follow-up before any discovery claims.

[Open the interactive field review](pages/review/index.html) locally, or [on claude.ai](https://claude.ai/artifact/2SMnmcgFzWZpWb3sFR7BbL), to see the sky map, inspect
all three misses and compare the controls. The review also shows the one close JPL position
and its conflicting direction of motion. See the [results and limits](RESULTS.md), [field summary](results/run3/summary.json),
[141 tracks](results/run3/catalog.csv) and [118 recovery decisions](results/run3/recovery.csv).

[![Run 3 snapshot across the 18 Roman detectors. Teal circles mark westward tracks, orange diamonds eastward tracks and crosses the three misses.](pages/review/run3-map.png)](pages/review/index.html)

## Run 2

Run 2 is done: all 18 detectors of program 1083's night on the ecliptic (30 Sep – 1 Oct 2026).

- 118 moving objects confirmed: each found in 23 F146 frames and seen again where predicted in 96 later F106 and
  F158 frames, 3 to 13 hours on. About 430 per square degree to F146 ≈ 28.3 AB, where the search finds half.
- Brightness: each object re-measured on a stack whose median template leaves it out (`pipeline/photometry_check.py`),
  with each detector's own zero point (`pipeline/zeropoints.py`: 26.95–27.36 in F146; runs 1 and 2 used 26.977 on all
  18). The search's own measurement misses 0.29 mag of light, up to 1.9 at the bright end; the brightest object is
  F146 23.8. The count of objects climbs by 10^0.36 per magnitude (0.32–0.40), close to JWST's 0.29. A first fit said
  0.76: it mixed the search's magnitudes with the planted movers' completeness scale.
- Colours, first look (`pipeline/colors.py`): F106 − F158 for the 24 best-measured objects has median −0.11, the
  Sun's about −0.12; single colours are rough, because the three filters were taken hours apart.
- Distances from one night, by parallax: Roman's acceleration makes a distant object's drift speed up overnight by
  an amount that shrinks with distance. 107 measured; the middle half sit 34–53 AU from the Sun. For 78 the "8 AU"
  reading of the same drift is ruled out at 3σ or more. Checked by planting copies of every object at 8, 20 and
  45 AU: 259 of 318 come back inside their 1σ interval, median recovered/true 0.996–1.005.
- The field sits on Neptune's trailing Lagrange point: L5, as Roman saw it, falls on detector WFI12. 12 objects
  sit near Neptune's distance; one night cannot tell an L5 Trojan from a Plutino.
- The mirrored control (paths drifting east) turned up 2 real bodies drifting east, both on WFI02. P1 is 5.8 AU
  from the Sun by parallax, on an eccentric orbit; P2, 4.1 AU and slower than a circular orbit there, is probably a
  Hilda. P2's distance needed its F158 stop stacked along curved tracks (`pipeline/curve_scan.py`).
- [JPL check](results/known_objects.json), Dec 12: no nominal match within 8″ for the 118 westward and two eastward tracks. Discovery status remains open.

## Pages

Open [the interactive review](pages/review/index.html) in a local browser, including directly from disk.
Step through aligned stacks in three filters. Inspect the curved distance scans, injected-source
recovery by speed, and real versus shuffled counts. [Field totals](pages/review/index.html#field)
maps each detector, links missed IDs to their Run 2 images and compares sensitivity. Select a
detector on the map and choose **View signals** to inspect its evidence. Use **Export CSV** for
the current view or **All tracks** for the combined Run 3 catalogue. On claude.ai the viewer blocks
downloads, so there the same buttons copy the CSV to the clipboard. The JPL tab shows all 120
earlier tracks, their nearest predictions, and the effect of varying the matching radius.
Run `python3 -I pages/review/build.py` after updating the detector reports or JPL catalogue.
The small bundle uses the existing images in `pages/field/img/`.

| Page | What it is | Live copy |
|---|---|---|
| `pages/review/index.html` | Run 3 field review: each track's aligned stacks, the focal-plane map, depth curves, the controls and the JPL cross-check. `python3 -I pages/review/build.py` writes its `data.js`. Opens from disk. The live copy carries the 120 object images from `pages/field/img/` as its own files, under `field/`. | https://claude.ai/artifact/2SMnmcgFzWZpWb3sFR7BbL |
| `pages/field/index.html` | Whole field: detector map with every track, where the field points in the solar system, the parallax ruler and distances, brightness against completeness, a blinking gallery of all 118, the mirrored control, per-detector table, copyable catalogue. Needs its `field.json` and `img/` beside it (serve the folder: `python -m http.server`). | https://claude.ai/artifact/UWMnZsDBUFRfvk2jNYSC3d |
| `pages/roadmap/index.html` | Status and roadmap: what exists, what broke and got fixed, and every next step as a star chart (this week on the Mac, run 3 on the CUDA box, science quests, a machine that watches the bucket). Built by `python3 pages/roadmap/build.py` from `pages/roadmap/roadmap.json`, which also writes `ROADMAP.md`. | https://claude.ai/artifact/DzjkdeVvQ248Aj8DaUxAZi |
| `pages/guide/index.html` | How Blink works: the method from first principles, in plain language, with live pieces (brightness calculator, drift curve, a shift-and-stack demo, the threshold, the parallax ruler, the field's geometry), the timeline of this work, how sure each claim is, and which machine can run what. Built by `python pages/guide/build.py` from `pages/guide/guide_src.html` and the results; needs `img/` beside it. | https://claude.ai/artifact/JfYHyTQACm2u4RDY2JuZqJ |
| `pages/sandbox.html` | Teaching sandbox: synthetic Roman and TESS frames, drag a path, sweep every path, read distance and size; map of the public bucket | https://claude.ai/artifact/ESpFEPFCMvTb9Qbw7E1df9 |
| `pages/run1_report.html` | Run 1 report: detector map, three-epoch blinks of each object, controls, completeness, table | https://claude.ai/artifact/Sh422Rc9xgvGr6FpVdZR5c |

Links between pages point at the live copies. Links to data and notes open the file on GitHub's `blink` branch,
so they also work from claude.ai, where a relative path to the repository has nothing to open.

`pages/*_src.html` are the sources of the two single-file pages; `python pages/build_pages.py [--report <assets.json>]`
injects their data. The field page's data and images come from `pipeline/field_summary.py`.

## Layout

| Path | What it holds |
|---|---|
| `bucket/` | List the public bucket and read every exposure's header with HTTP range requests. Outputs go to `work/bucket/`; committed copies are in `bucket/manifests/` (16,051 exposures in `exposures.csv.gz`). |
| `pipeline/` | Run 1 scripts (`fetch.sh`, `prep.py`, `drift.py`, `psf_width.py`, `search.py`, `vet.py`, `completeness.py`, `confirm_prep.py`, `confirm.py`, `sky_positions.py`, `fast_local.py`, `report_assets.py`) and run 2's: `rangeio.py` + `prep_remote.py` (range-read frame access), `run_detector.sh` / `run_field.sh` (one resumable chain per detector), `object_assets.py`, `cutouts.py`, `observer_state.py`, `astrometry.py` + `run_astrometry.sh` (parallax), `curve_scan.py` (curved-track stacking for near bodies), `photometry_check.py` (total magnitudes, with fake-mover check), `zeropoints.py`, `plant_photometry.py`, `plant_readout_sim.py`, `count_slope.py`, `colors.py`, `geometry.py`, `field_summary.py`, `known_objects.py` (JPL check, for a machine that can reach it). File lists in `pipeline/lists/`. |
| `results/run1/` | WFI07: candidate, vetted, confirmed and object lists, grid, completeness, frame metadata, stamp sheets, parallax. |
| `results/run2/wfiNN/` | The same for the other 17 detectors, plus mirrored-peak confirmations and parallax (`astrometry*.json`). |
| `results/` | `field_catalog.csv/.json` (all 118; `mag` is the total F146 magnitude, `mag_search` the search's), `prograde_catalog.json`, `observer.json` (Roman's state per frame), `geometry.json`, `zeropoints.json`, `photometry_check.json`, `count_slope.json`, `colors.json`. |
| `work/` | Downloads, frame arrays and cutouts (about 17 GB left after run 2). Ignored by git, rebuilt by the steps below. |

## Restoring Run 2 cutouts

From this directory with Python 3.11+ and NumPy, run the following with the two archives in order.

```bash
python -I pipeline/verify_cutouts.py /path/to/blink_cutouts_{1,2}_of_2.zip --restore
cmp work/cutouts.json results/cutouts.json
python -I pipeline/photometry_check.py --out work/photometry_check.json
```

The verifier checks both ZIP layers, catalogue positions, frame counts, registration and weights.
It writes 121 files under the ignored `work/cutouts/` tree, including a wider second cutout for P2.
The manifest records SHA-256 hashes. Existing files must match. Omit `--restore` to inspect the archives alone.
The photometry step also uses SciPy and reproduces the total F146 magnitudes for 120 objects.
Full-frame searches still require the original detector frames.

## WFI07 reference for Run 3

Install the dependencies below with Python 3.11 or newer. From `experiments/blink/` run

```bash
F=work/prep/f146_wfi07
R=work/baseline/wfi07
python -I pipeline/prep_remote.py 1083 pipeline/lists/f146_wfi07.list "$F"
python -I pipeline/psf_width.py "$F"
python -I pipeline/search.py "$F" "$R"
python -I pipeline/vet.py "$F" "$R"
python -I pipeline/reference.py "$R"
```

[CPU baseline](results/wfi07_cpu.json) records the full map hash and catalogue comparison.
WFI07 is archived under `results/run1/` and was carried forward into Run 2.
Keep the CPU arrays under `work/`. For the Run 3 gate use
`python -I pipeline/reference.py NEW_RUN --cpu "$R"`. It requires identical valid pixels, an RMS
difference at most 0.05σ and the exact candidate records, including their scores.

## Run 3 on Apple silicon

Use Python 3.12, the packages below, certifi and MLX (tested with 0.32.5). After the CPU commands above,
run the comparison on the same machine. The search checks the actual maps again before processing a new detector.

```bash
python -I pipeline/search.py "$F" work/metal/wfi07 --metal
python -I pipeline/reference.py work/metal/wfi07 --cpu "$R"
BLINK_METAL=1 python -I -m pytest -q tests
python -I pipeline/run3.py --detectors wfi07 --download
```

Completed reports in `results/run3/wfiNN.json` are checkpoints. A saved detector is skipped, including
those in this checkout. For an independent reproduction, use a fresh copy of this directory with
`results/run3/` and `work/` omitted. Keep that copy separate. Select additional detectors with
`--detectors wfi01 wfi02` or use `--all` for the remaining field. Downloads require `--download`.
The full job reads about 12 GB per missing detector over HTTPS. Each detector uses about 17 GB of
temporary files, with 20 GiB of free space reserved at stage checks. The default reclaims marked
arrays after saving the measurements and small image stacks. Pre-existing unmanaged frame directories
are left alone. Use `--retain` to debug. Resume an interruption with the same command and code version.

Each report includes real and shuffled peaks, the vetting results, independent confirmation with
sideways controls for eastward tracks, masked-aperture photometry, and 200 injected objects including
individual outcomes and speed bins. Completeness refers to finding a peak. A missing 50% crossing
means that the planted range did not constrain it. See the dated [implementation notes](NOTEBOOK.md).

### Checking the field tables

After all 18 reports are present, run `python -I pipeline/run3_tables.py` locally. It replays
the threshold decisions for the sky and shuffled controls and checks the Run 2 associations.
It writes two tables under `results/run3/` without downloading frames.

- `catalog.csv` has one row per confirmed track, including its three filter scores, joint
  later score, nearest nominal JPL position and separation, and the curved search trials
  where applicable. Positions are detector pixels and degrees at the given UTC. Velocities
  are the vetted F146 motion in pixels/hour. Eastward trial distances in AU and velocity
  adjustments describe the search maximum. A value at a boundary cannot constrain a distance.
  A blank magnitude means photometry was unavailable. A blank Run 2 ID means no counterpart
  in the earlier search. Neither condition changes the confirmation decision.
- `recovery.csv` keeps all 118 earlier westward IDs, including misses. The nearby counts
  use the same per-coordinate limits (3 pixels and 1.6 pixels/hour) at the indicated stage.
  Refinement can move a candidate into or out of that box. A blank nearby score means no
  matching entry in that table. It does not measure the significance below threshold.

## One-detector CUDA pilot

`pipeline/colab_pilot.py` uses the [official Google Colab CLI](https://github.com/googlecolab/google-colab-cli)
(tested CLI 0.8.1). Sign in locally with `colab usage`. With an idle paid account,
`python -I pipeline/colab_pilot.py --start` provisions one L4 and **spends compute units**.
The launcher packages the listed files from local Git HEAD, with no Drive mount, credentials or local
frame arrays. The VM downloads the public WFI07 reference frames, runs the CPU and CUDA comparison
and only then searches WFI02. The result files and usage ledger stay in ignored `work/colab-pilot/`.

The client polls the rate and balance and stops on any unmetered or additional assignment. The working
budget is 12 units including previous attempts recorded in the ledger. Local and remote timers allow
at most 45 minutes, shortened for the measured rate. This leaves margin within 15 units. These are
software controls, without a provider-side billing lock. Confirm shutdown with `colab usage`.
Check the JSON outputs before incorporating them into the field summary.

For a standalone NVIDIA host, install CuPy for the local CUDA toolkit. Use the same reference steps
with `--cuda` and `work/cuda/wfi07` in place of the Apple options. Set `BLINK_BACKEND=cuda` for
Run 3 and also `BLINK_TEST_GPU=1` for the GPU test. The full CPU map is required on that host.

## Remaining detectors on Colab

From this directory with the CLI signed in, the following **spends compute units** when there
are missing reports. It requires the checked WFI07 and WFI02 reports, an idle paid account and
the same Python environment as the pilot. Leave the computer online during the run.

```bash
python -I pipeline/colab_field.py --start --cli work/colab-env/bin/colab
```

The launcher packages the inputs from Git HEAD. One L4 (T4 if allocation fails) repeats the
WFI07 CPU/GPU comparison before processing batches of four. The VM fetches the public frames
directly, overlaps one detector of prefetch with computation, and releases each set after
validation. Only small reports return to the Mac. For each detector the client checks the
SHA-256 digest, comparison record, controls, catalogue, photometry, stamps and JPL separations,
then rebuilds the summary and review. Completed detectors are skipped on restart.

Keep the ignored `work/colab-field/meter.json` across attempts. The controller allows 32 of
35 units and at most nine hours per session. It tracks both balance changes and elapsed time
at the highest observed rate with a margin. It requires one metered assignment at ≤4 units/hr.
Both local and remote timers can stop the session. These software controls depend on the CLI
and service. Verify zero assignments with `colab usage` on exit, including after an interruption.

## Rechecking the WFI02 miss

The post-run diagnostic is optional. It requires only the 24 search exposures. From this directory,
the following uses temporary storage and leaves a small `results/run3/wfi02_checks.json` file.

```bash
mkdir -p work
D=$(mktemp -d work/wfi02-check.XXXXXX)
sed 's/_wfi07_/_wfi02_/g' pipeline/lists/f146_wfi07.list > "$D/f146.list"
python -I pipeline/prep_remote.py 1083 "$D/f146.list" "$D/f146"
python -I pipeline/diagnose_wfi02.py "$D/f146"
```

The diagnostic leaves the frames in the new scratch directory for inspection. Once checked,
the directory can be discarded. The test never promotes a sub-threshold object.

## Rebuilding

Run everything from this folder. Needs numpy, scipy, pillow, astropy, asdf, `roman_datamodels`, `gwcs` and lz4.
The bucket is public over HTTPS (`https://stpubdata.s3.amazonaws.com/roman/public/...`), no AWS account.
`python -I` keeps the interpreter from importing anything sitting next to downloaded data.

Run 2 (about 6 minutes per detector on 2 cores and 7 GB of memory; frame arrays are deleted after each):

```bash
bash pipeline/run_field.sh                         # all 18, resumable; log in work/run2_field.log
python -I pipeline/observer_state.py work/prep/f146_wfi01/wcs work/prep/confirm_wfi01/wcs results/observer.json
bash pipeline/run_astrometry.sh                    # parallax for every object, with planted copies at 8, 20, 45 AU
python -I pipeline/curve_scan.py work/cutouts/wfi02_p2/mirror_977_561.npz   # near bodies: curved-track stacking (repeat per object;
                                                   # results kept in results/run2/wfi02/curve_scan_mirror.json)
python -I pipeline/field_summary.py pages/field    # catalogue, page data and images
python -I pipeline/zeropoints.py                   # each detector's AB zero points, from the frames' own keywords
python -I pipeline/photometry_check.py             # total magnitudes from the cutouts, with a fake mover beside each object
python -I pipeline/plant_photometry.py results/run1/plants/inject1 results/run1/plants/inject2   # how bright the search reads planted movers
python -I pipeline/count_slope.py                  # completeness on the real objects' scale, and the count slope
python -I pipeline/colors.py                       # F106 and F158 magnitudes, near-infrared colours
python -I pipeline/geometry.py pages/field/field.json results/geometry.json && python -I pipeline/field_summary.py pages/field
python3 pages/guide/build.py                       # the guide page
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

## Catalogue check and next steps

- **Known objects.** `python pipeline/known_objects.py` asks JPL's SB Identification API which catalogued bodies were
  in the field as seen from Roman (heliocentric state from `results/observer.json`) and matches them to the
  catalogue. `--dry-run` prints the request; the reply is saved to `work/sb_ident_response.json`.
- **Eastward movers.** Run 3 widened the search to 60 pixels/hour. Check the three distance
  maxima at 2 AU and the refinements at the velocity limit before interpreting distances.
- **Sensitivity.** Run 3 used a separate template for each exposure. A direct comparison of the
  templates would need the same injected sources and calibration for both searches.
- **Controls.** Test how often displaced or shuffled tracks approach real ones during follow-up.
  Each of the three westward shuffled passes was within one pixel of a bright real track in
  multiple later exposures.
- **A vetting model.** Injected movers are labelled examples that never touch a real label; the 118 confirmed
  objects and the control peaks are the exam. The JWST team behind the deepest TNO survey so far used a network
  for the same job.
- **Colours.** A first look is in `results/colors.json`. Better ones need each filter's stack split in time to
  follow brightness changes from spin, and the same night repeated.
- **Other nights.** No other Roman visit to this spot is in the bucket as of Dec 8, so orbits wait. Program 1054's
  bulge fields are next.

## Where ML Ratchet comes in

Vetting is the natural model. Synthetic movers built from the measured PSF and injected into real frames are
labelled examples that never touch a real label; confirmed objects and the control peaks make a real exam. Repo
rules apply: no real labelled training example, never commit downloads, plain writing.

## Reading the JPL result

The [SB Identification query](https://ssd-api.jpl.nasa.gov/doc/sb_ident.html) used Roman’s heliocentric state at
2026-09-30 17:24:54 UTC, a one-arcminute field margin, two-pass propagation and no magnitude cut.
The second pass listed 103 predictions, 45 on detector footprints. None of the 120 Run 2 tracks met the 8″ rule.
The closest was #54 and 189674 at 14.68″, moving in opposite directions. The service returned rates
in arcseconds per hour and no position errors. The Run 2 distances use the field tangent plane.

For Run 3 the separation is spherical. The [motion check](results/run3/motion.json) compares
the angular rates for pairs within 8″. Rebuild it with `python -I pipeline/run3_motion.py --download`
and then `python3 -I pages/review/build.py`. Only the central exposure's small WCS calibration
is needed per affected detector. The check maps the vetted F146 velocity into local east and
north over a one-minute interval and preserves JPL's RA and Dec rate columns. The review compares
the signed declination rates. This is a follow-up check and does not change the search cuts.

One slow westward prediction, [2020 KO54](https://ssd-api.jpl.nasa.gov/sbdb.api?sstr=2020%20KO54), was
75.9″ from #52. JPL had only 15 observations over 28 days. Its nominal position is poorly constrained.
A missing match at one epoch cannot establish a discovery. Follow-up requires orbit and track comparisons.

To replay a saved response, use `python -I pipeline/known_objects.py --from-file work/sb_ident_response.json`.
The processed table includes the query URL, units, nearest neighbours and every positional association.
