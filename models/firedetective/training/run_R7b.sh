#!/bin/bash
# 16 Dec 2026 (owner decision 7): the 27 Nov matched pair R6c / R7f repeated with BI blanked in blind mode (and, as a
# test, BI and ERC). Same banks as 27 Nov (train_v1 shards 0-30, train_v2 0-2, train_v3 0-59; frozen set val_v3),
# R6's recipe, 3 seeds per arm, 12 runs in parallel. Then: python3 rung_R7b.py -> rung_R7b.json
cd "$(dirname "$0")"
WORK=$(python3 -c "import _paths; print(_paths.WORK)"); mkdir -p "$WORK/logs" "$WORK/models"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
B="--banks train_v1:31,train_v2:3,train_v3 --val val_v3 --drop-feats elong"
for s in 0 1 2; do
  nice -n 5 python3 train.py R6cbs$s $B --seed $s --blind-blank bi > $WORK/logs/train_R6cbs$s.log 2>&1 &
  nice -n 5 python3 train.py R7fbs$s $B --seed $s --blind-blank bi --flag-sd1 > $WORK/logs/train_R7fbs$s.log 2>&1 &
  nice -n 5 python3 train.py R6cbes$s $B --seed $s --blind-blank bi,erc > $WORK/logs/train_R6cbes$s.log 2>&1 &
  nice -n 5 python3 train.py R7fbes$s $B --seed $s --blind-blank bi,erc --flag-sd1 > $WORK/logs/train_R7fbes$s.log 2>&1 &
done
wait
for r in R6cb R7fb R6cbe R7fbe; do echo "{\"members\": [\"${r}s0\", \"${r}s1\", \"${r}s2\"]}" > $WORK/models/$r.ens.json; done
echo ALLDONE > $WORK/logs/run_R7b.done
