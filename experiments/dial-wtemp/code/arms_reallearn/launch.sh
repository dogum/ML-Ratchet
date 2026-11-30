#!/bin/bash
# usage: launch.sh <name> <python args...>  -> setsid nohup, nice, one thread; real PID in work/pids/<name>.pid
N=$1; shift
cd /home/claude/wtemp/arms_reallearn
source /home/claude/wtemp/arms_common/env.sh
setsid nohup nice -n 5 bash -c 'echo $$ > work/pids/'"$N"'.pid; exec python3 "$@"' _ "$@" > work/logs/$N.log 2>&1 < /dev/null &
