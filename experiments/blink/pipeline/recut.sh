#!/usr/bin/env bash
# recut.sh <detector number> <main|mirror> <pad px> <out folder> <x,y> [<x,y> ...] : cutouts around named confirmed
# objects, cut again from the public frames. Run from experiments/blink.
# Re-fetches the detector's 24 F146 and 96 later frames by range requests and runs cutouts.py on the saved decisions
# (results/run2/wfiNN/[mirror_]confirmed.json; WFI07 reads results/run1/), keeping only the named objects. Nothing is
# searched or re-decided. Skips the fetch when the boxes already exist. Frame arrays are deleted at the end.
set -euo pipefail
PY=${PY:-python3}
D="wfi$1"; TAG=$2; PAD=$3; K=$4; shift 4; P=1083
F=work/prep/f146_$D; C=work/prep/confirm_$D; L=work/lists; RUN=$K/run_$TAG
R=results/run2/$D; [ "$D" = wfi07 ] && R=results/run1
SRC=$R/confirmed.json; [ "$TAG" = mirror ] && SRC=$R/mirror_confirmed.json
mkdir -p "$L" "$RUN"
t0=$(date +%s); say() { echo "[$D $(( $(date +%s) - t0 ))s] $*"; }

$PY -I - "$SRC" "$RUN/confirmed.json" "$@" <<'EOF'
import json, sys
src, out, want = sys.argv[1], sys.argv[2], [tuple(float(v) for v in s.split(",")) for s in sys.argv[3:]]
rows = [c for c in json.load(open(src)) if c.get("confirmed")]
keep = [c for c in rows if any(abs(c["x"] - x) < 1 and abs(c["y"] - y) < 1 for x, y in want)]
if len(keep) != len(want):
    sys.exit(f"found {len(keep)} of {len(want)} named objects in {src}")
json.dump(keep, open(out, "w"), indent=1)
EOF

missing=0
for xy in "$@"; do ls "$K/${TAG}_${xy%,*}_${xy#*,}.npz" >/dev/null 2>&1 || missing=1; done
if [ "$missing" = 1 ]; then
  sed "s/_wfi07_/_${D}_/" pipeline/lists/f146_wfi07.list > "$L/f146_$D.list"
  sed "s/_wfi07_/_${D}_/" pipeline/lists/confirm_wfi07.list > "$L/confirm_$D.list"
  have_frames() { [ -f "$1/meta.json" ] && [ "$(ls "$1"/sci_*.npy 2>/dev/null | wc -l)" -ge "$2" ]; }
  have_frames "$F" 24 || { say "prep search frames"; $PY -I pipeline/prep_remote.py $P "$L/f146_$D.list" "$F" > "$K/prep_$D.log" 2>&1; }
  REF=$($PY -I -c "
import json, math, numpy as np
f = json.load(open('$F/meta.json'))['frames']
mx, my = np.median([g['dx'] for g in f]), np.median([g['dy'] for g in f])
g = [g for g in f if math.hypot(g['dx'] - mx, g['dy'] - my) <= 0.15][0]
print('$F/wcs/' + g['file'].replace('_cal.asdf', '_wcs.asdf'))")
  have_frames "$C" 96 || { say "confirmation frames"; $PY -I pipeline/prep_remote.py $P "$L/confirm_$D.list" "$C" --f16 --ref "$REF" > "$K/prep_confirm_$D.log" 2>&1; }
  say "cutouts ($TAG, pad $PAD)"
  $PY -I pipeline/cutouts.py "$F" "$C" "$RUN" "$K" --tag "$TAG" --ref-wcs "$REF" --pad "$PAD" >> "$K/cutouts_$D.log" 2>&1
  rm -f "$F"/*.npy "$C"/*.npy
fi
say "cutouts ready"
