#!/usr/bin/env bash
# run_detector.sh <detector number, e.g. 01> : the full run-2 chain for one detector of the 1083 ecliptic field.
# Run from experiments/blink. Each step is skipped when its output already exists, so a stopped run resumes, and a
# finished detector re-run only does steps added since (frames are fetched again only if such a step needs them).
# Frame arrays are deleted at the end; results land in results/run2/wfiNN/, astrometry cutouts in work/cutouts/wfiNN/.
# Added during run 2 (NOTEBOOK 2026-12-10): confirmation of mirrored-search peaks that pass vetting, their page
# assets, and per-object cutouts.
set -euo pipefail
PY=${PY:-python3}
D="wfi$1"; P=1083
W=work/run2/$D; R=results/run2/$D; L=work/lists; F=work/prep/f146_$D; C=work/prep/confirm_$D; K=work/cutouts/$D
mkdir -p "$W" "$R" "$L"
sed "s/_wfi07_/_${D}_/" pipeline/lists/f146_wfi07.list > "$L/f146_$D.list"
sed "s/_wfi07_/_${D}_/" pipeline/lists/confirm_wfi07.list > "$L/confirm_$D.list"
t0=$(date +%s); say() { echo "[$D $(( $(date +%s) - t0 ))s] $*"; }
have_frames() { [ -f "$1/meta.json" ] && [ "$(ls "$1"/sci_*.npy 2>/dev/null | wc -l)" -ge "$2" ]; }
need_f146() {
  have_frames "$F" 24 || { say "prep search frames"; $PY -I pipeline/prep_remote.py $P "$L/f146_$D.list" "$F" > "$W/prep.log" 2>&1; }
  [ -f "$F/psf_avg.npy" ] || $PY -I pipeline/psf_width.py "$F" > "$W/psf.log" 2>&1
}
need_confirm() {
  have_frames "$C" 96 || { say "confirmation frames"; $PY -I pipeline/prep_remote.py $P "$L/confirm_$D.list" "$C" --f16 --ref "$REF" > "$W/prep_confirm.log" 2>&1; }
}
passed() { $PY -I -c "import json, os; p='$1'; print(sum(bool(v.get('$2')) for v in json.load(open(p))) if os.path.exists(p) else 0)"; }

if [ ! -f "$W/main/grid.json" ] || [ ! -f "$W/mirror/grid.json" ] || [ ! -f "$R/assets.json" ]; then need_f146; fi
if [ ! -f "$W/main/grid.json" ] || [ ! -f "$W/mirror/grid.json" ]; then
  say "search + mirrored control"
  [ -f "$W/main/grid.json" ] || $PY -I pipeline/search.py "$F" "$W/main" > "$W/search.log" 2>&1 &
  [ -f "$W/mirror/grid.json" ] || $PY -I pipeline/search.py "$F" "$W/mirror" --mirror > "$W/mirror.log" 2>&1
  wait
fi
[ -f "$W/main/vetted.json" ] || { say "vet"; $PY -I pipeline/vet.py "$F" "$W/main" --png "$R/main_stamps.png" > "$W/vet.log" 2>&1; }
[ -f "$W/mirror/vetted.json" ] || $PY -I pipeline/vet.py "$F" "$W/mirror" > "$W/vet_mirror.log" 2>&1

# reference WCS for confirmation (first kept search frame) and a mid-sequence WCS for sky positions
read REF MID < <($PY -I -c "
import json, math, numpy as np
m = json.load(open('$F/meta.json')); f = m['frames']
mx, my = np.median([g['dx'] for g in f]), np.median([g['dy'] for g in f])
FR = [g for g in f if math.hypot(g['dx'] - mx, g['dy'] - my) <= 0.15]
w = lambda g: '$F/wcs/' + g['file'].replace('_cal.asdf', '_wcs.asdf')
print(w(FR[0]), w(FR[len(FR) // 2]))")

NV=$(passed "$W/main/vetted.json" passed); NM=$(passed "$W/mirror/vetted.json" passed)
if [ "$NV" -gt 0 ]; then
  if [ ! -f "$W/main/confirmed.json" ] || [ ! -f "$R/assets.json" ]; then need_confirm; fi
  [ -f "$W/main/confirmed.json" ] || { say "confirm ($NV)"; $PY -I pipeline/confirm.py "$F" "$W/main" "$C" --nulls 150 --png "$R/confirm_stamps.png" > "$W/confirm.log" 2>&1; }
  [ -f "$W/main/objects.json" ] || $PY -I pipeline/sky_positions.py "$F" "$W/main" "$MID" > "$W/sky.log" 2>&1
fi
if [ "$NM" -gt 0 ]; then                       # mirrored peaks that passed vetting get the same confirmation test
  [ -f "$W/mirror/confirmed.json" ] || { need_confirm; say "confirm mirrored ($NM)"; $PY -I pipeline/confirm.py "$F" "$W/mirror" "$C" --nulls 150 --png "$R/mirror_confirm_stamps.png" > "$W/confirm_mirror.log" 2>&1; }
  [ -f "$W/mirror/objects.json" ] || $PY -I pipeline/sky_positions.py "$F" "$W/mirror" "$MID" > "$W/sky_mirror.log" 2>&1
fi
if [ ! -f "$R/assets.json" ]; then
  say "page assets"; need_f146
  if [ "$NV" -gt 0 ]; then $PY -I pipeline/object_assets.py "$F" "$C" "$W/main" "$R/assets.json" > "$W/assets.log" 2>&1
  else $PY -I pipeline/object_assets.py "$F" - "$W/main" "$R/assets.json" > "$W/assets.log" 2>&1; fi
fi
NMC=$(passed "$W/mirror/confirmed.json" confirmed); NVC=$(passed "$W/main/confirmed.json" confirmed)
if [ "$NMC" -gt 0 ] && [ ! -f "$R/mirror_assets.json" ]; then
  say "page assets, mirrored ($NMC confirmed)"; need_f146; need_confirm
  $PY -I pipeline/object_assets.py "$F" "$C" "$W/mirror" "$R/mirror_assets.json" > "$W/assets_mirror.log" 2>&1
fi
if [ ! -f "$W/cutouts.done" ]; then
  if [ "$NVC" -gt 0 ] || [ "$NMC" -gt 0 ]; then
    say "cutouts"; need_f146; need_confirm
    if [ "$NVC" -gt 0 ]; then $PY -I pipeline/cutouts.py "$F" "$C" "$W/main" "$K" --tag main --ref-wcs "$REF" > "$W/cutouts.log" 2>&1; fi
    if [ "$NMC" -gt 0 ]; then $PY -I pipeline/cutouts.py "$F" "$C" "$W/mirror" "$K" --tag mirror --ref-wcs "$REF" >> "$W/cutouts.log" 2>&1; fi
  fi
  touch "$W/cutouts.done"
fi

for f in candidates.json vetted.json confirmed.json objects.json grid.json; do [ -f "$W/main/$f" ] && cp "$W/main/$f" "$R/$f"; done
cp "$W/mirror/candidates.json" "$R/mirror_candidates.json"; cp "$W/mirror/vetted.json" "$R/mirror_vetted.json"
for f in confirmed objects; do if [ -f "$W/mirror/$f.json" ]; then cp "$W/mirror/$f.json" "$R/mirror_$f.json"; fi; done
cp "$F/meta.json" "$R/f146_meta.json"; if [ -f "$C/meta.json" ]; then cp "$C/meta.json" "$R/confirm_meta.json"; fi
rm -f "$F"/*.npy "$C"/*.npy
say "done: $(grep -h '^done' "$W/search.log" 2>/dev/null) | vetted $NV | $(tail -1 "$W/confirm.log" 2>/dev/null || echo 'nothing to confirm') | mirrored: vetted $NM, confirmed $NMC"
