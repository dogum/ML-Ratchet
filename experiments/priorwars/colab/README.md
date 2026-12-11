# Prior Wars round 2 on Colab

Runs `ROUND2_PREREG.md` on one Colab A100 (80 GB). Only after the owner has approved the pre-registration.

1. On the machine with the rebuilt inputs: `python experiments/priorwars/colab/make_bundle.py priorwars_round2_inputs.zip`
   (452 MB on 11 Dec 2026). Put the zip in Google Drive (My Drive).
2. In a Colab notebook with an A100 runtime:

```
from google.colab import drive; drive.mount('/content/drive')
!git clone -q -b claude/gpu-priorwars-r2-transit-sweep https://github.com/dogum/ML-Ratchet.git /content/mlr
%cd /content/mlr
!bash experiments/priorwars/colab/setup.sh /content/drive/MyDrive/priorwars_round2_inputs.zip /content/drive/MyDrive/priorwars_runs
!source experiments/priorwars/colab/env.sh && cd experiments/priorwars && PW_PROFILE=round2 bash run_round2.sh
!source experiments/priorwars/colab/env.sh && cd experiments/priorwars && PW_PROFILE=round1rerun bash run_round2.sh
```

`setup.sh` checks every file against `MANIFEST.json` and ends with `check_inputs.py`, which must list all six models.
Results land in `MyDrive/priorwars_runs/{round2,round1rerun}/` (`work/round2` and `work/round1rerun` link there). If the runtime disconnects, rerun the cells:
each run resumes, and `score` still refuses a second scoring.

Tested on 11 Dec 2026 under Linux (WSL, CPU): setup, `check_inputs.py` under all three profiles, and a round-2
`tune_dev` for BDG2 (P on dev -16.5342, as on Windows).
