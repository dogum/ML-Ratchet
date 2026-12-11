# Prior Wars round 2: readiness on the owner's PC (10-11 Dec 2026)

**11 Dec 2026: every input is rebuilt and checked.** See `ROUND2_PREREG.md` 7.5-7.6: BasinDetective matches round 1;
the other five are close and are labelled "new bank". The sections below are the state on 10 Dec, before the rebuild.
The inputs travel to Colab as one 452 MB zip (`colab/`). Tested under Linux (WSL, CPU) on a fresh clone: all 1,626
files pass their sha256, all six models are ready under round 1's settings, `round2` and `round1rerun`, and a round-2
`tune_dev` ran (BDG2, P on dev -16.5342 as on Windows). The test found and fixed three faults that would have cost a
Colab session: tabpfn 10.2.0 does not import with the newest scikit-learn (pinned 1.9.1); `check_inputs.py` loaded all
models in one process, where same-named training modules shadowed each other and PlantDetective and EnergyNet showed
not ready (so `run_round2.sh` would have skipped them); and PlantDetective's cached real windows sat under the profile's
folder, which is empty in a new round.

**Round 2 cannot run as a clean repeat on this machine yet. None of the six arms has its round-1 inputs here.**
Nothing was fitted on any real row and no exam label was read. This note is what was checked and what the owner
has to decide before the first run.

## The machine

- RTX 3080, 10,240 MiB, CUDA 12.8 through torch 2.11 in the repository venv (native Windows).
- `tabpfn` 10.2.0 installed from PyPI into that venv. It added packages and changed none (torch, numpy and
  scikit-learn untouched).
- TabPFN-v2 weights downloaded from Hugging Face without a login, as in round 1, into the git-ignored
  `experiments/priorwars/work/weights/`:
  - `TabPFN-v2-reg/tabpfn-v2-regressor.ckpt`: 44,390,977 bytes, sha256 `2ab5a07d5c41dfe6…`;
  - `TabPFN-v2-clf/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`: 29,009,539 bytes, sha256 `cf8c519c01eaf161…`.

## GPU memory at round-2 sizes

Random data of each arm's width, round 2's settings (`n_estimators` 8, a 4,096-row test batch), one regressor fit plus
one predict, peak memory from `torch.cuda.max_memory_allocated`. Same `tabpfn` 10.2.0 and TabPFN-v2 weights on both.

**Google Colab, A100-SXM4 80 GB (Linux), 10 Dec 2026.** All twelve cases fit with room to spare:

| Arm | Columns | 8,192 rows | 10,000 rows |
|---|---|---|---|
| RECS | 13 | 1.2 GiB, 5.6 s | 1.3 GiB, 4.0 s |
| GridPulse | 87 | 5.6 GiB, 16.8 s | 6.3 GiB, 20.6 s |
| BDG2 | 113 | 7.1 GiB, 20.8 s | 8.1 GiB, 26.3 s |
| EnergyNet | 150 | 9.3 GiB, 27.0 s | 10.7 GiB, 35.5 s |
| BasinDetective | 151 | 9.4 GiB, 27.2 s | 10.7 GiB, 35.6 s |
| PlantDetective | 172 | 10.3 GiB, 31.7 s | 11.8 GiB, 38.2 s |

**The owner's RTX 3080 under Windows.** The same package needs far more memory there:

| Columns | Context rows | Peak allocated | Wall time |
|---|---|---|---|
| 13 | 1,024 | 5.0 GiB | 7 s |
| 13 | 2,048 | 9.5 GiB | 101 s |
| 13 | 8,192 | 36.5 GiB | 825 s |
| 13 | 10,000 | 44.5 GiB | 964 s |

Above 10 GiB, Windows moved the excess into system RAM instead of raising an out-of-memory error, so the fits ran but
very slowly. torch's own attention kernel is not the cause: on the same card it used 0.03 GiB for 10,000 rows. The
blow-up is in how TabPFN runs under native Windows; why was not traced.

So:

- **Round 2 runs on the Colab A100.** The largest arm needs 11.8 GiB. A 40 GB card would also do; `ROUND2_PREREG.md`
  section 7.4 records this.
- **Native Windows cannot run round 2.** WSL on the same 3080 may behave like Colab (the largest arm would just fit in
  10 GiB); that was not tested.
- At about 20 to 40 s per fit, round 2's few hundred fits are a few hours of A100 time.

## What `check_inputs.py` found (PW_PROFILE=round2, PW_DEVICE=cuda)

The model workspaces on this PC came from the model imports (Nov 2026), not from the cloud sandbox that ran round 1
on 18-19 Nov. That sandbox's `work/` folders are not here.

| Arm | Round 1 used | On this PC | Missing |
|---|---|---|---|
| gridpulse | banks `train_p1` + `train_p1b`, frozen set `val_p2s.npz`, rung r5 | `bank_val_p2`, `val_p2r.npz`, `noise.npz` | both training banks and `val_p2s.npz` |
| basindetective | `bank/<physics>/shard_*.npz`, `feats/real_{dev,exam}.npz` | no workspace | everything |
| bldg_recs, bldg_bdg2 | bank features `feats/f2/` (R9 bank shards 0-59, 900-904) | `feats/f3`, `feats/f4`, `feats/real`, bank `p12` | `feats/f2` |
| plantdetective | `set_v2.npz`, `R4_ens_s0-2` (v1.0) | `set_v2p11.npz`, `R4_ens_s0-2` | `set_v2.npz` |
| energynet | banks `train_v4`, `val_v4`, rung `r6_ens` (v1.0) | banks `train2*`, `val2`, checkpoints `r6_s1`-`r6_s4` | both v4 banks; v1.0's `r6_ens` (in `energynet-v1.0.zip`, see below) |

## Can a rebuilt input be shown to be round 1's own?

Round 1 hashed only its pre-registration text (`prereg_log.json`), not its banks. But two files it shipped pin the
inputs down well enough to test a rebuild, without TabPFN and without an exam label:

- `scores/<arm>/tune_sim.json` holds `n_pool` (the simulated pool size) and `P_on_simval`: the released network's
  scores on the 400 frozen simulated rows. A rebuilt frozen set that gives the same pool size and the same P scores to
  the last digit is, for this purpose, the same rows.
- `scores/<arm>/tune_dev.json` holds `n_dev` and the dev CV scores. A rebuilt dev feature file can be checked the same
  way, by rerunning round 1's CPU tuning (`PW_PROFILE` unset) and comparing.

So the order would be: rebuild one arm's inputs with its own training scripts and seeds, run the two checks, and only
then let round 2 touch it. An arm whose rebuild does not match runs as **new bank**, as `ROUND2_PREREG.md` section 6
already says.

## Decisions for the owner

1. **Approve or edit `ROUND2_PREREG.md`**, including the draft amendments in its section 7. Nothing touches an exam
   until that is done.
2. **Where to run.** Colab's A100 (tested above; the owner has credits). Native Windows is ruled out.
3. **Inputs.** Either:
   - (a) rebuild the missing banks and features with each model's own scripts, verify them as above, and mark any that
     do not match as "new bank"; or
   - (b) drop the arms that cannot be rebuilt cheaply (BasinDetective has no workspace at all) and say so; or
   - (c) find the 18-19 Nov sandbox workspaces. Checked on 10 Dec: the sandbox was reset on 28 Nov and its release
     zips hold no bank or feature file. Only (a) and (b) remain. `priorwars-v1.0.zip` does hold round 1's saved exam
     predictions, which `ROUND2_PREREG.md` 7.1 uses to check a rebuild.
4. **EnergyNet's v1.0 P** is settled: the v1.0 release zip holds `rungs.json` and all five members of `r6_ens`
   (`r5_phev`, `r6_s1` to `r6_s4`). The local files with those names are a later run and are not used
   (`ROUND2_PREREG.md` 7.3).
