#!/usr/bin/env bash
# flagged_distances.sh <detector number> <x,y> [<x,y> ...] : distances for Run 2 objects flagged "faint", "edge" or
# "inconsistent" (no parallax distance). Run from experiments/blink.
# Re-fetches the detector's frames by range requests, cuts wider boxes (--pad 40) around the named objects only,
# using the saved Run 2 decisions in results/run2/wfiNN/confirmed.json, then runs curve_scan.py and astrometry.py on
# each box. Nothing is searched or re-decided. Frame arrays are deleted at the end. Outputs in work/flagged/wfiNN/.
set -euo pipefail
PY=${PY:-python3}
D="wfi$1"; shift; P=1083
F=work/prep/f146_$D; C=work/prep/confirm_$D; L=work/lists; W=work/flagged/$D; K=$W/cutouts
mkdir -p "$L" "$W/run" "$K"
t0=$(date +%s); say() { echo "[$D $(( $(date +%s) - t0 ))s] $*"; }
sed "s/_wfi07_/_${D}_/" pipeline/lists/f146_wfi07.list > "$L/f146_$D.list"
sed "s/_wfi07_/_${D}_/" pipeline/lists/confirm_wfi07.list > "$L/confirm_$D.list"
have_frames() { [ -f "$1/meta.json" ] && [ "$(ls "$1"/sci_*.npy 2>/dev/null | wc -l)" -ge "$2" ]; }

# the named objects only, as Run 2 confirmed them
$PY -I - "results/run2/$D/confirmed.json" "$W/run/confirmed.json" "$@" <<'EOF'
import json, sys
src, out, want = sys.argv[1], sys.argv[2], [tuple(float(v) for v in s.split(",")) for s in sys.argv[3:]]
rows = [c for c in json.load(open(src)) if c.get("confirmed")]
keep = [c for c in rows if any(abs(c["x"] - x) < 1 and abs(c["y"] - y) < 1 for x, y in want)]
if len(keep) != len(want):
    sys.exit(f"found {len(keep)} of {len(want)} named objects in {src}")
json.dump(keep, open(out, "w"), indent=1)
EOF

if ! ls "$K"/main_*.npz >/dev/null 2>&1; then
  have_frames "$F" 24 || { say "prep search frames"; $PY -I pipeline/prep_remote.py $P "$L/f146_$D.list" "$F" > "$W/prep.log" 2>&1; }
  REF=$($PY -I -c "
import json, math, numpy as np
f = json.load(open('$F/meta.json'))['frames']
mx, my = np.median([g['dx'] for g in f]), np.median([g['dy'] for g in f])
g = [g for g in f if math.hypot(g['dx'] - mx, g['dy'] - my) <= 0.15][0]
print('$F/wcs/' + g['file'].replace('_cal.asdf', '_wcs.asdf'))")
  have_frames "$C" 96 || { say "confirmation frames"; $PY -I pipeline/prep_remote.py $P "$L/confirm_$D.list" "$C" --f16 --ref "$REF" > "$W/prep_confirm.log" 2>&1; }
  say "cutouts (pad 40)"
  $PY -I pipeline/cutouts.py "$F" "$C" "$W/run" "$K" --tag main --ref-wcs "$REF" --pad 40 > "$W/cutouts.log" 2>&1
fi
for z in "$K"/main_*.npz; do
  b=$(basename "$z" .npz)
  [ -f "$W/curve_$b.json" ] || { say "curve scan $b"; $PY -I pipeline/curve_scan.py "$z" --out "$W/curve_$b.json" > "$W/curve_$b.log" 2>&1; }
done
[ -f "$W/astrometry.json" ] || { say "astrometry"; $PY -I pipeline/astrometry.py "$K"/main_*.npz --out "$W/astrometry.json" --inject 8 20 45 > "$W/astrometry.log" 2>&1; }
rm -f "$F"/*.npy "$C"/*.npy
say "done"
