#!/bin/bash
# sequential job queue for agent Z (one job at a time). usage: queue.sh "cmd1" "cmd2" ...  (waits for logs/wait.pid first)
cd /home/claude/wtemp/arms_zero
source /home/claude/wtemp/arms_common/env.sh
export NUMBA_CACHE_DIR=/home/claude/wtemp/arms_zero/.numba
W=${WAITPID:-logs/wait.pid}; if [ -f $W ]; then while kill -0 $(cat $W) 2>/dev/null; do sleep 20; done; fi
for c in "$@"; do
  echo "$(date +%T) START $c" >> logs/queue.log
  nice -n 5 bash -c "$c" >> logs/queue_jobs.log 2>&1
  echo "$(date +%T) END rc=$? $c" >> logs/queue.log
done
