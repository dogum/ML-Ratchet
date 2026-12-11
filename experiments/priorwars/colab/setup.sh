#!/bin/bash
# Prior Wars round 2 on Colab: unpack the inputs bundle onto this clone and check every model is ready.
#     bash experiments/priorwars/colab/setup.sh <bundle.zip>          (from the repository root)
# Then:  source experiments/priorwars/colab/env.sh; cd experiments/priorwars; bash run_round2.sh
set -eu
REPO=$(pwd)
pip install -q -r experiments/priorwars/colab/requirements.txt   # tabpfn 10.2.0 fails to import with newer scikit-learn; torch stays Colab's
python3 -m zipfile -e "$1" "$REPO"
python3 - "$REPO" <<'PY'
import hashlib, json, sys
r = sys.argv[1]; m = json.load(open(f'{r}/experiments/priorwars/colab/MANIFEST.json')); bad = []
for p, v in m.items():
    if hashlib.sha256(open(f'{r}/{p}', 'rb').read()).hexdigest() != v['sha256']: bad.append(p)
print(len(m), 'files checked,', len(bad), 'bad', bad[:5]); sys.exit(1 if bad else 0)
PY
# v1.0's sandbox code carries the Windows paths it was rebuilt under (ROUND2_PREREG.md 7.5): point them at this clone.
grep -rl "C:/Developer/mlr-pw2" experiments/priorwars/work/v1 --include=*.py | xargs -r sed -i "s#C:/Developer/mlr-pw2#$REPO#g"
grep -rl "C:/Developer/ML-ratchet" experiments/priorwars/work/v1 --include=*.py | xargs -r sed -i "s#C:/Developer/ML-ratchet#$REPO#g"
V1=$REPO/experiments/priorwars/work/v1
cat > experiments/priorwars/colab/env.sh <<ENV
export PW_WORK_ENERGYNET=$V1/road/roadsim-roaddata-v1.0/energynet
export PW_WORK_BUILDINGDETECTIVE=$V1/bldg/detective
export TABPFN_WEIGHTS=$REPO/experiments/priorwars/work/weights
export PW_DEVICE=cuda
ENV
source experiments/priorwars/colab/env.sh
cd experiments/priorwars && python3 check_inputs.py
