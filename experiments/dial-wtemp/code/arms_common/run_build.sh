#!/bin/bash
# usage: run_build.sh NAME [NAME ...]   builds then assembles each bank in order (resumable)
source /home/claude/wtemp/arms_common/env.sh
cd /home/claude/wtemp/arms_common
for n in "$@"; do
  if [ ! -f data/$n/X.npy ]; then
    python3 build_banks.py $n || exit 1
    python3 build_banks.py assemble $n || exit 1
  fi
done
