#!/bin/bash
# compact progress of agent Rb's jobs
cd /home/claude/wtemp/arms_realphys
for n in calib_rest r1_members r2_r1_members r3_r0_members r2_k0 r3_k0; do
  p=$(cat logs/$n.pid 2>/dev/null); a=$(kill -0 $p 2>/dev/null && echo run || echo END)
  last=$(grep -E "trained|basins" logs/$n.log 2>/dev/null | tail -1 | cut -c1-90)
  st=$(grep "^step" logs/$n.log 2>/dev/null | tail -1 | cut -d' ' -f1-2)
  echo "$n [$a] $st | $last"
done
for a in r1_calib_discrepancy r2_phys_residual r3_phys_penalty; do echo "$a weights: $(ls $a/work/cand/*/weights/ 2>/dev/null | grep -c npz)"; done
ls r1_calib_discrepancy/work/calib/*/ | wc -l
grep -E "^total_rss " /sys/fs/cgroup/memory/process_api/*/claude-code-bash/memory.stat
