#!/bin/bash
# second side pass: the two short targets after g1_chronos in the driver's order (logistic, p0_physics), while g1 runs
cd /home/claude/wtemp/harness; source env.sh; unset WTEMP_EXAM_RUN
for t in logistic p0_physics; do
  R=results/exam_20261128T125117/rows/$t
  if [ -e $R ]; then echo "$(date -Is) skip $t (already started)"; continue; fi
  echo "$(date -Is) start $t"; python3 -u exam.py --worker $t --mode exam --run-id 20261128T125117; echo "$(date -Is) $t exit $?"
done
