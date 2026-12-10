#!/usr/bin/env bash
# run_field.sh [detector numbers...] : run_detector.sh for each detector in turn; a failure is logged and skipped.
cd "$(dirname "$0")/.."
DETS=${@:-"01 02 03 04 05 06 08 09 10 11 12 13 14 15 16 17 18"}
for d in $DETS; do
  bash pipeline/run_detector.sh "$d" >> "work/run2_field.log" 2>&1 || echo "[wfi$d] FAILED (exit $?)" >> "work/run2_field.log"
done
echo "field done $(date -u +%H:%M)" >> work/run2_field.log
