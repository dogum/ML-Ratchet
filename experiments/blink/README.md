# Blink: moving objects in Roman's public data

Shift-and-stack search for faint, slow-moving bodies (Kuiper Belt objects and beyond) in the Roman Space
Telescope's public calibrated frames. The search is classical: nothing here is trained yet. Write-up:
[`docs/experiments/blink.md`](../../docs/experiments/blink.md). Rules fixed before the first search:
[`PREREG.md`](PREREG.md). Dated notebook: [`NOTEBOOK.md`](NOTEBOOK.md). Results: [`RESULTS.md`](RESULTS.md),
[`results.json`](results.json).

## Status, 2026-12-10

Run 1 is done. On one of 18 detectors (WFI07) of program 1083's ecliptic field, the search found 9 moving objects in
23 F146 frames, and all 9 reappeared where predicted in 96 later F106 and F158 frames, 3 to 13 hours on. Their
drift puts them 36–64 AU out if their orbits are circular. They have not been checked against known objects yet.

## Pages

Both are self-contained HTML; open them straight from disk.

| Page | What it is | Live copy |
|---|---|---|
| `pages/sandbox.html` | Teaching sandbox: synthetic Roman and TESS frames, drag a path, sweep every path, read distance and size; map of the public bucket | https://claude.ai/artifact/ESpFEPFCMvTb9Qbw7E1df9 |
| `pages/run1_report.html` | Run 1 report: detector map, three-epoch blinks of each object, controls, completeness, table | https://claude.ai/artifact/Sh422Rc9xgvGr6FpVdZR5c |

`pages/*_src.html` are the sources; `python pages/build_pages.py [--report <assets.json>]` injects the data.

## Layout

| Path | What it holds |
|---|---|
| `bucket/` | List the public bucket and read every exposure's header with HTTP range requests. Outputs go to `work/bucket/`; committed copies are in `bucket/manifests/` (16,051 exposures in `exposures.csv.gz`). |
| `pipeline/` | `fetch.sh` downloads, `prep.py` frame extraction, registration and expected drift, `psf_width.py`, `search.py` the search, `vet.py` vetting and stamps, `completeness.py`, `confirm_prep.py` + `confirm.py` confirmation in later frames, `sky_positions.py`, `fast_local.py`, `report_assets.py`. File lists in `pipeline/lists/`. |
| `results/run1/` | Candidate, vetted, confirmed and object lists, grid, completeness, frame metadata, stamp sheets. |
| `work/` | Downloads and intermediate arrays (about 30 GB for run 1). Ignored by git, rebuilt by the steps below. |

## Rebuilding

Run everything from this folder. Needs numpy, scipy, pillow, astropy, `roman_datamodels` and `gwcs`. The bucket is
public over HTTPS (`https://stpubdata.s3.amazonaws.com/roman/public/...`), no AWS account. `python -I` keeps the
interpreter from importing anything sitting next to downloaded data.

Bucket survey (optional: `bucket/manifests/` already holds its output):

```bash
python bucket/list_programs.py 1006,1008,...,1096 L2      # program ids from the bucket's top level
python bucket/harvest_headers.py                           # 16k range reads, ~10 min
python bucket/summarize.py && python bucket/bucket_json.py && python bucket/bucket_json2.py
python pages/build_pages.py
```

Run 1 (about 26 GB of downloads; the search takes about two minutes per detector on one core):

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

## Where ML Ratchet comes in

Vetting is the natural model. Synthetic movers built from the measured PSF and injected into real frames are
labelled examples that never touch a real label; confirmed objects and the control peaks make a real exam. Repo
rules apply: no real labelled training example, never commit downloads, plain writing.

## Help wanted

- `ssd-api.jpl.nasa.gov` (JPL small-body identification) is not reachable from the cloud workspace, so the
  known-object check has to run somewhere that can reach it, with Roman's L2 position as the observer.
