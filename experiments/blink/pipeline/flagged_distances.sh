#!/usr/bin/env bash
# flagged_distances.sh <detector number> <x,y> [<x,y> ...] : distances for Run 2 objects flagged "faint", "edge" or
# "inconsistent" (no parallax distance). Run from experiments/blink.
# Cuts wider boxes (--pad 40) around the named objects with recut.sh, from the saved Run 2 decisions, then runs
# curve_scan.py and astrometry.py on each box. Nothing is searched or re-decided. Outputs in work/flagged/wfiNN/.
set -euo pipefail
PY=${PY:-python3}
D="wfi$1"; shift
W=work/flagged/$D; K=$W/cutouts
mkdir -p "$W"
t0=$(date +%s); say() { echo "[$D $(( $(date +%s) - t0 ))s] $*"; }
bash pipeline/recut.sh "${D#wfi}" main 40 "$K" "$@"
for z in "$K"/main_*.npz; do
  b=$(basename "$z" .npz)
  [ -f "$W/curve_$b.json" ] || { say "curve scan $b"; $PY -I pipeline/curve_scan.py "$z" --out "$W/curve_$b.json" > "$W/curve_$b.log" 2>&1; }
done
[ -f "$W/astrometry.json" ] || { say "astrometry"; $PY -I pipeline/astrometry.py "$K"/main_*.npz --out "$W/astrometry.json" --inject 8 20 45 > "$W/astrometry.log" 2>&1; }
say "done"
