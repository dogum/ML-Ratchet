#!/bin/bash
# 16 Dec 2026: fire-only blind mode. As run_R7w.sh, and blind rows also lose the static inputs (fuel, canopy, terrain,
# season), so the blind wind can only come from the fire's own sequence. Then: python3 rung_R7w.py -> rung_R7w.json
cd "$(dirname "$0")"
WORK=$(python3 -c "import _paths; print(_paths.WORK)"); mkdir -p "$WORK/logs" "$WORK/models"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
B="--banks train_v1:31,train_v2:3,train_v3 --val val_v3 --drop-feats elong"
W="tmmx,rmin,rmax,fm100,fm1000,erc,bi,pr,vpd"
for s in 0 1 2; do
  nice -n 5 python3 train.py R6cxs$s $B --seed $s --blind-blank $W --blind-static > $WORK/logs/train_R6cxs$s.log 2>&1 &
  nice -n 5 python3 train.py R7fxs$s $B --seed $s --blind-blank $W --blind-static --flag-sd1 > $WORK/logs/train_R7fxs$s.log 2>&1 &
done
wait
for r in R6cx R7fx; do echo "{\"members\": [\"${r}s0\", \"${r}s1\", \"${r}s2\"]}" > $WORK/models/$r.ens.json; done
echo ALLDONE > $WORK/logs/run_R7x.done
