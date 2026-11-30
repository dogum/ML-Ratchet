#!/bin/bash
# compact progress of agent Rb's worker chains (07:18 relaunch)
cd /home/claude/wtemp/arms_realphys
for n in workerA workerB; do
  p=$(cat logs/$n.pid 2>/dev/null); a=$(kill -0 $p 2>/dev/null && echo run || echo END)
  echo "$n [$a] $(grep -E 'trained|basins|Error|error' logs/$n.log | tail -1 | cut -c1-80) | $(grep '^step' logs/$n.log | tail -1 | cut -d' ' -f1-2)"
done
echo "weights r1/r1 $(ls r1_calib_discrepancy/work/cand/r1/weights | wc -l)/16  r2/r1 $(ls r2_phys_residual/work/cand/r1/weights | wc -l)/16  r3/r0 $(ls r3_phys_penalty/work/cand/r0/weights | wc -l)/16  calib $(ls r1_calib_discrepancy/work/calib/*/ | wc -l)/15"
echo "load $(cut -d" " -f1-3 /proc/loadavg)  mem $(( $(cat /sys/fs/cgroup/memory/process_api/*/claude-code-bash/memory.usage_in_bytes | head -1) / 1048576 )) MB  rss(MB) $(ps -o rss=,comm= -g $(cat logs/workerA.pid),$(cat logs/workerB.pid) 2>/dev/null | awk "\$2~/python/{printf \"%d \", \$1/1024}")"
