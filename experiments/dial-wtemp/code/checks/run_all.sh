#!/bin/bash
# Re-run every StreamHeat check (one thread, nice). About 2 minutes, plus the dev replay (tools/dev_replay.py).
set -e
source /home/claude/wtemp/streamheat/env.sh
cd /home/claude/wtemp/checks
for c in check_analytic check_ledger check_limits check_reference check_reach check_speed check_generator; do
  [ -f $c.py ] && nice -n 5 python3 $c.py > /dev/null && echo "$c done"
done
python3 - <<'PY'
import json, glob
for f in sorted(glob.glob('*.json')):
    d = json.load(open(f))
    print(f, 'pass' if d.get('pass', d.get('all_pass', True)) else 'FAIL')
PY
