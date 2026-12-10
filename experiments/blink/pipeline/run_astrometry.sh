#!/usr/bin/env bash
# run_astrometry.sh [detector numbers...] : parallax astrometry on the saved cutouts (work/cutouts/wfiNN), each object
# measured as found and as planted copies at fixed distances, so every object carries its own check of the method.
# Writes results/run2/wfiNN/astrometry.json (and astrometry_mirror.json for confirmed mirrored peaks); WFI07 -> results/run1.
cd "$(dirname "$0")/.."
PY=${PY:-python3}
for d in ${@:-01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18}; do
  D=wfi$d; K=work/cutouts/$D; R=results/run2/$D; [ "$d" = 07 ] && R=results/run1
  if ls $K/main_*.npz > /dev/null 2>&1 && [ ! -f "$R/astrometry.json" ]; then
    $PY -I pipeline/astrometry.py $K/main_*.npz --out "$R/astrometry.json" --inject 8 20 45 > "work/astrometry_$D.log" 2>&1 || echo "$D main FAILED"
  fi
  if ls $K/mirror_*.npz > /dev/null 2>&1 && [ ! -f "$R/astrometry_mirror.json" ]; then
    $PY -I pipeline/astrometry.py $K/mirror_*.npz --out "$R/astrometry_mirror.json" --inject 4.5 8 45 >> "work/astrometry_$D.log" 2>&1 || echo "$D mirror FAILED"
  fi
  echo "$D $(date -u +%H:%M)"
done
