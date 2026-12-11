#!/bin/bash
# The whole Colab run (README.md): unpack and check the inputs, then round 2 and its round-1-settings control.
#     bash experiments/priorwars/colab/run_all.sh          (from the clone's root, Google Drive mounted)
# Resumable: rerun after a disconnect. Every work folder and console log is in Drive (MyDrive/priorwars_runs).
set -eu
BUNDLE=${BUNDLE:-/content/drive/MyDrive/priorwars_round2_inputs.zip}
RES=${RES:-/content/drive/MyDrive/priorwars_runs}
mkdir -p "$RES"
bash experiments/priorwars/colab/setup.sh "$BUNDLE" "$RES"
source experiments/priorwars/colab/env.sh
cd experiments/priorwars
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "commit $(git rev-parse --short HEAD)" | tee -a "$RES/console.log"
for p in round2 round1rerun; do
  echo "$(date -u +%F' '%T) start $p" | tee -a "$RES/console.log"
  PW_PROFILE=$p bash run_round2.sh 2>&1 | tee -a "$RES/console.log"
done
echo "$(date -u +%F' '%T) all done" | tee -a "$RES/console.log"
