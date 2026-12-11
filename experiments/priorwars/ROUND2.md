# Prior Wars round 2: the same experiment on a GPU

**Status (7 Dec 2026): scripts and a draft pre-registration. Nothing has been run. No result exists.**

**10 Dec 2026:** no arm's round-1 inputs survive, so they are rebuilt (draft amendments in `ROUND2_PREREG.md` section
7). Round 2 runs on a Colab A100 80 GB, where every arm fits in under 12 GiB; native Windows cannot run it. See
[`ROUND2_READINESS.md`](ROUND2_READINESS.md).

**11 Dec 2026: run and scored** on a Colab L4 (no A100 was free). Results: [`ROUND2_RESULTS.md`](ROUND2_RESULTS.md).
All 18 verdicts match the round-1-settings control, so round 1 was not limited by compute. Round 1's C2 count did not
replicate on rebuilt simulated banks.

Round 1's write-up says to read every TabPFN arm as a lower bound: TabPFN-v2 ran with `n_estimators = 2`, on one CPU
core, under a 2 GiB cap, with contexts cut to 1,024 to 2,560 rows. Round 2 reruns the six exams with those limits
removed and nothing else changed. What changes, what does not and why are in
[`ROUND2_PREREG.md`](ROUND2_PREREG.md). Read that first; it is a draft until the owner approves it.

## What was added

| File | What it does |
|---|---|
| `ROUND2_PREREG.md` | The round-2 pre-registration draft. A run copies it to `WORK/PREREG.md`, appends each model's section and freezes it before that model's exam. |
| `round2.py` | The round-2 settings, read by `harness.py` when `PW_PROFILE=round2`. |
| `check_inputs.py` | Lists which models have their banks, features, checkpoints and TabPFN weights on this machine. Reads no exam label. |
| `run_round2.sh` | Runs every ready model through tune_dev, tune_sim, freeze, exam_predict and score, then `make_results.py`. |
| `round2_colab.ipynb` | The same, as a Google Colab notebook with the work folder on Drive. |

`harness.py`, `tp_common.py` and `pw_paths.py` gained the `PW_PROFILE` / `PW_DEVICE` switches. With both unset they
behave as on 18-19 Nov (`tests/test_priorwars_round2.py` checks the constants against Amendment A1's table).

A round-2 run writes only to `WORK/round2/`. It keeps its own `PREREG.md` and `prereg_log.json` there and never
accepts round 1's freeze: `exam_predict` refuses until the round-2 section for that model is frozen.

## What a run needs that the repository does not have

1. **A CUDA GPU.** Any card with 16 GB should hold these tables at 10,000 rows; this was not measured.
2. **`tabpfn==10.2.0`** and the two TabPFN-v2 checkpoints in `WORK/../weights/` (or `TABPFN_WEIGHTS`):
   `TabPFN-v2-reg/tabpfn-v2-regressor.ckpt` and `TabPFN-v2-clf/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`.
3. **Each model's training workspace** (`$ML_RATCHET_WORK/<id>` or `models/<id>/work`):

| Model | Needs in its workspace |
|---|---|
| gridpulse | its `common.DATA`: dev and exam features, banks, `val_p2s.npz` |
| basindetective | `bank/<physics>/shard_*.npz`, `feats/real_{dev,exam}.npz` and `_meta.parquet` |
| bldg_recs, bldg_bdg2 | `buildingdetective`: `feats/f2/<mode>_*.npz`, `feats/real/<split>_<name>.npz` and `.json` |
| plantdetective | `data/set_v2.npz`, `data/models/R4_ens_s*.npz` (v1.0), the real CAMPD features |
| energynet | `data/bank_*`, `data/real_ved_*.npz`, `*_meta.parquet`, `data/exam_ved.parquet`, `ckpt/` with the v1.0 (r6_ens) members |

   The best source is the 18-19 Nov workspaces themselves. A regenerated bank is not the same simulated rows
   (`ROUND2_PREREG.md`, section 6). EnergyNet's v1.0 checkpoints are not in the repository at all.

## To run

```bash
cd experiments/priorwars
export ML_RATCHET_WORK=/path/with/the/workspaces
PW_PROFILE=round2 PW_DEVICE=cuda python check_inputs.py     # what is ready
bash run_round2.sh                                           # every ready model; or: bash run_round2.sh gridpulse
```

## Not done

- No round-2 number. The round-2 code path was run only on a toy table with ridge regression in place of TabPFN
  (`tests/test_priorwars_round2.py`). TabPFN on CUDA through this harness has not been run once.
- `make_results.py` and `make_page.py` build one round's tables. A page that shows round 1 and round 2 side by side
  is not written.
- The eight models round 1 skipped still have no adapters.
- The later TabPFN weights are not used. That is the owner's decision (licence and account).

Built with PriorLabs-TabPFN.
