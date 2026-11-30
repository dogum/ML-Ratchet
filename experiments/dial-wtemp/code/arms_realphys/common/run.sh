#!/bin/bash
# usage: run.sh NAME cmd...   -> setsid nohup nice job, real PID in logs/NAME.pid, log in logs/NAME.log
source /home/claude/wtemp/arms_common/env.sh
export NUMBA_CACHE_DIR=/home/claude/wtemp/arms_realphys/.numba
cd /home/claude/wtemp/arms_realphys/common
N=$1; shift
setsid nohup nice -n 5 bash -c 'echo $$ > /home/claude/wtemp/arms_realphys/logs/'$N'.pid; exec "$@"' _ "$@" > /home/claude/wtemp/arms_realphys/logs/$N.log 2>&1 < /dev/null &
