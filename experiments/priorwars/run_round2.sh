#!/bin/bash
# Prior Wars round 2 on one GPU (ROUND2.md, ROUND2_PREREG.md). Run from experiments/priorwars:
#     bash run_round2.sh [<model> ...]            default: every model check_inputs.py finds ready
# Per model, in order: tune_dev, tune_sim, its PREREG section and freeze, exam_predict, score. A model whose stage fails
# is left where it stopped and the next model starts. Everything is resumable; score still refuses a second run.
# Writes only under pw_paths.WORK (.../priorwars/round2). The shipped round-1 record is never touched.
set -u
cd "$(dirname "$0")"
export PW_PROFILE=${PW_PROFILE:-round2} PW_DEVICE=${PW_DEVICE:-cuda} TABPFN_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
PY=${PW_PYTHON:-python3}
W=$($PY -c 'import pw_paths; print(pw_paths.WORK)')
mkdir -p "$W/logs"
if [ ! -f "$W/PREREG.md" ]; then cp ROUND2_PREREG.md "$W/PREREG.md"; echo "started $W/PREREG.md from ROUND2_PREREG.md"; fi
if [ $# -gt 0 ]; then MODELS="$*"; else MODELS=$($PY check_inputs.py | sed -n 's/^ready: //p'); fi
[ "$MODELS" = none ] && { echo "no model is ready: run check_inputs.py"; exit 1; }
for m in $MODELS; do
  for s in tune_dev tune_sim prereg exam_predict score; do
    [ $s = tune_dev ] && [ -f "$W/$m/tune_dev.json" ] && continue
    [ $s = prereg ] && grep -q "\"$m\"" "$W/prereg_log.json" 2>/dev/null && continue
    [ $s = score ] && [ -f "$W/$m/exam_scores.json" ] && { echo "$m already scored"; continue; }
    echo "$(date +%T) $m $s"
    if [ $s = prereg ]; then
      n=$(grep -cE '^## [0-9]+\.' "$W/PREREG.md")
      { $PY prereg_section.py $m $n > "$W/$m/prereg_section.md" \
        && printf '\n' >> "$W/PREREG.md" && cat "$W/$m/prereg_section.md" >> "$W/PREREG.md" \
        && $PY freeze.py $m; } >> "$W/logs/${m}_prereg.log" 2>&1
    else
      $PY harness.py $m $s >> "$W/logs/${m}_${s}.log" 2>&1
    fi
    rc=$?
    if [ $rc -ne 0 ]; then echo "$(date +%T) $m $s FAILED (rc $rc): see $W/logs/${m}_${s}.log"; break; fi
  done
done
$PY make_results.py && echo "results: $W/results.json, $W/results_tables.md"
