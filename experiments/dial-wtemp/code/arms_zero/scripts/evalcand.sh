#!/bin/bash
# evaluate a candidate rung folder: dev gate (arms_common/evaluate_dev.py, headline k0) + frozen sim val (600 sims)
# usage: evalcand.sh <arm_dir_name> <rung>
cd /home/claude/wtemp/arms_zero
d=/home/claude/wtemp/arms_zero/$1/work/$2
python3 /home/claude/wtemp/arms_common/evaluate_dev.py $d --tag $2 && python3 scripts/val_eval.py $d $2
