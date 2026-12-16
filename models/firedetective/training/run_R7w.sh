#!/bin/bash
# 16 Dec 2026 (owner's choice after rung_R7b): weather-blind mode. The 27 Nov matched pair R6c / R7f repeated with every
# weather input blanked in blind mode (tmmx, rmin, rmax, fm100, fm1000, erc, bi, pr, vpd; wind was already hidden), so
# the blind wind can only come from the fire's own growth, fuel, terrain and season. Same banks and recipe as
# run_R7b.sh, 3 seeds per arm, 6 runs in parallel. Then: python3 rung_R7w.py -> rung_R7w.json
cd "$(dirname "$0")"
WORK=$(python3 -c "import _paths; print(_paths.WORK)"); mkdir -p "$WORK/logs" "$WORK/models"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
B="--banks train_v1:31,train_v2:3,train_v3 --val val_v3 --drop-feats elong"
W="tmmx,rmin,rmax,fm100,fm1000,erc,bi,pr,vpd"
for s in 0 1 2; do
  nice -n 5 python3 train.py R6cws$s $B --seed $s --blind-blank $W > $WORK/logs/train_R6cws$s.log 2>&1 &
  nice -n 5 python3 train.py R7fws$s $B --seed $s --blind-blank $W --flag-sd1 > $WORK/logs/train_R7fws$s.log 2>&1 &
done
wait
for r in R6cw R7fw; do echo "{\"members\": [\"${r}s0\", \"${r}s1\", \"${r}s2\"]}" > $WORK/models/$r.ens.json; done
echo ALLDONE > $WORK/logs/run_R7w.done
